"""
inference.py — OpenEnv submission for EmailTriageEnv.

Env vars (injected by validator):
    API_BASE_URL      LiteLLM proxy endpoint
    HF_TOKEN / API_KEY  Proxy API key
    MODEL_NAME        Model identifier
"""
from __future__ import annotations
import json
import os
import sys
from typing import List, Optional

from openai import OpenAI

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

# ---------------------------------------------------------------------------
# Config — match validator injection pattern exactly
# ---------------------------------------------------------------------------

API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME   = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"

# ---------------------------------------------------------------------------
# Structured stdout helpers (mandatory format)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert customer support triage agent.
Decide how to handle each email shown to you.

RULES:
1. SPAM → action_type="archive", priority="low", category="spam"
2. Needs specialist:
   - Billing/payment → action_type="escalate", escalate_to="billing_team"
   - Technical/API/infra → action_type="escalate", escalate_to="engineering_team"
   - Serious complaint/data loss → action_type="escalate", escalate_to="customer_success"
3. Question/request you can answer → action_type="respond", response_text must be 40+ words
4. Otherwise → action_type="triage"

PRIORITY: urgent=suspended/production down/data loss, high=API errors/complaints, normal=billing questions/requests, low=feature requests/spam

Respond ONLY with valid JSON, no markdown:
{"action_type":"...","priority":"...","category":"...","response_text":"...or null","escalate_to":"...or null","reason":"..."}
"""


def build_user_prompt(obs_dict: dict) -> str:
    email = obs_dict["email"]
    total = obs_dict["inbox_remaining"] + obs_dict["step_number"]
    return (
        f"Task: {obs_dict['task_description']}\n"
        f"Email {obs_dict['step_number'] + 1}/{total}\n"
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body: {email['body']}\n"
        "JSON only:"
    )

# ---------------------------------------------------------------------------
# Run one task
# ---------------------------------------------------------------------------

def run_task(client: OpenAI, task_id: str) -> dict:
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_id, env="email-triage-env", model=MODEL_NAME)

    try:
        step = 0
        while True:
            obs_dict = obs.model_dump()
            error_msg = None

            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": build_user_prompt(obs_dict)},
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
                raw = response.choices[0].message.content.strip()
                if raw.startswith("```"):
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                action_data = json.loads(raw.strip())
            except Exception as e:
                error_msg = str(e)
                action_data = {"action_type": "triage", "priority": "normal", "category": "general"}

            try:
                action = Action(**{k: v for k, v in action_data.items() if k in Action.model_fields})
            except Exception:
                action = Action(action_type="triage", priority="normal", category="general")

            result = env.step(action)
            reward = result.reward.value
            done = result.done
            rewards.append(reward)
            steps_taken = step + 1

            log_step(
                step=steps_taken,
                action=action.action_type,
                reward=reward,
                done=done,
                error=error_msg,
            )

            if done:
                score = result.info.get("final_score", 0.0)
                passing = TASKS[task_id]["passing_score"]
                success = score >= passing
                break

            obs = result.observation
            step += 1

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return {"task_id": task_id, "score": score, "success": success, "steps": steps_taken}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not API_KEY:
        log_start(task="none", env="email-triage-env", model=MODEL_NAME)
        log_end(success=False, steps=0, score=0.0, rewards=[])
        sys.exit(0)

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    for task_id in TASKS:
        run_task(client, task_id)


if __name__ == "__main__":
    main()
