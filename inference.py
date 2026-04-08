"""
inference.py — OpenEnv submission inference script for EmailTriageEnv.

Env vars injected by validator:
    API_BASE_URL   LiteLLM proxy base URL
    API_KEY        Proxy API key
    MODEL_NAME     Model identifier
"""
from __future__ import annotations
import json
import os
import sys

from openai import OpenAI

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

SYSTEM_PROMPT = """You are an expert customer support triage agent.
You will be shown one email at a time and must decide how to handle it.

DECISION RULES (follow strictly):
1. SPAM → action_type="archive", priority="low", category="spam"
2. Needs specialist:
   - Billing/payment issues → action_type="escalate", escalate_to="billing_team"
   - Technical/API/infra issues → action_type="escalate", escalate_to="engineering_team"
   - Serious complaints, data loss → action_type="escalate", escalate_to="customer_success"
3. Question/request you can answer → action_type="respond", response_text must be 40+ words
4. Otherwise → action_type="triage"

PRIORITY: urgent=account suspended/production down/data loss, high=API errors/complaints, normal=billing questions/requests, low=feature requests/spam

Respond ONLY with valid JSON, no markdown:
{"action_type":"...","priority":"...","category":"...","response_text":"...or null","escalate_to":"...or null","reason":"..."}
"""


def build_user_prompt(obs_dict: dict) -> str:
    email = obs_dict["email"]
    total = obs_dict["inbox_remaining"] + obs_dict["step_number"]
    return (
        f"Task: {obs_dict['task_description']}\n\n"
        f"Email {obs_dict['step_number'] + 1}/{total}\n"
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body: {email['body']}\n\n"
        "JSON only:"
    )


def run_task(client: OpenAI, model_name: str, task_id: str) -> dict:
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    step_num = 0

    while True:
        obs_dict = obs.model_dump()

        # Call LLM — no silent fallback, let it raise so we know if proxy fails
        response = client.chat.completions.create(
            model=model_name,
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

        try:
            action_data = json.loads(raw.strip())
        except json.JSONDecodeError:
            action_data = {"action_type": "triage", "priority": "normal", "category": "general"}

        try:
            action = Action(**{k: v for k, v in action_data.items() if k in Action.model_fields})
        except Exception:
            action = Action(action_type="triage", priority="normal", category="general")

        result = env.step(action)

        print(
            f"[STEP] task={task_id} step={step_num} email_id={obs_dict['email']['id']} "
            f"action={action.action_type} priority={action.priority} "
            f"category={action.category} reward={result.reward.value:.4f} "
            f"feedback={result.reward.feedback!r}",
            flush=True,
        )

        step_num += 1

        if result.done:
            return {
                "task_id":     task_id,
                "final_score": result.info.get("final_score", 0.0),
                "passed":      result.info.get("passed", False),
                "steps":       step_num,
            }

        obs = result.observation


def main():
    api_base_url = os.environ["API_BASE_URL"].strip()
    model_name   = os.environ["MODEL_NAME"].strip()
    api_key      = os.environ["API_KEY"].strip()

    # Ensure base URL ends without trailing slash; LiteLLM expects /v1 suffix
    if not api_base_url.endswith("/v1"):
        api_base_url = api_base_url.rstrip("/") + "/v1"

    print(f"[DEBUG] base_url={api_base_url} model={model_name} key_prefix={api_key[:8]}...", flush=True)

    client   = OpenAI(base_url=api_base_url, api_key=api_key)
    task_ids = list(TASKS.keys())

    print(f"[START] task={','.join(task_ids)} model={model_name}", flush=True)

    results = []
    for task_id in task_ids:
        result = run_task(client, model_name, task_id)
        results.append(result)
        print(
            f"[END] task={task_id} score={result['final_score']:.4f} "
            f"passed={result['passed']} steps={result['steps']}",
            flush=True,
        )

    avg_score = sum(r["final_score"] for r in results) / len(results)
    print(f"[END] avg_score={round(avg_score, 4)} tasks={len(results)}", flush=True)


if __name__ == "__main__":
    main()
