"""
inference.py — OpenEnv submission inference script for EmailTriageEnv.

Required environment variables:
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier to use for inference.
    HF_TOKEN       Your Hugging Face / API key.

Usage:
    export API_BASE_URL=https://api-inference.huggingface.co/v1
    export MODEL_NAME=nvidia/Llama-3.1-Nemotron-70B-Instruct-HF
    export HF_TOKEN=hf_...
    python inference.py
"""
from __future__ import annotations
import json
import os
import sys
import time

from openai import OpenAI

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

# ---------------------------------------------------------------------------
# Config from environment variables (mandatory)
# ---------------------------------------------------------------------------

API_BASE_URL = os.environ.get("API_BASE_URL")
MODEL_NAME   = os.environ.get("MODEL_NAME")
HF_TOKEN     = os.environ.get("HF_TOKEN")

if not API_BASE_URL or not MODEL_NAME or not HF_TOKEN:
    print("ERROR: API_BASE_URL, MODEL_NAME, and HF_TOKEN must all be set.", file=sys.stderr)
    sys.exit(1)

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert customer support triage agent.
You will be shown one email at a time and must decide how to handle it.

Respond ONLY with a valid JSON object:
{
  "action_type": "triage" | "respond" | "escalate" | "archive" | "skip",
  "priority": "urgent" | "high" | "normal" | "low",
  "category": "billing" | "technical" | "general" | "spam" | "complaint" | "request",
  "response_text": "<reply to customer, if responding>",
  "escalate_to": "billing_team" | "engineering_team" | "customer_success" | null,
  "reason": "<brief reason>"
}

Rules:
- Always set priority and category.
- Use archive for spam, escalate for specialist issues, respond when a reply is needed.
- Never skip urgent emails.
"""


def build_user_prompt(obs_dict: dict) -> str:
    email = obs_dict["email"]
    total = obs_dict["inbox_remaining"] + obs_dict["step_number"]
    return (
        f"Task: {obs_dict['task_description']}\n\n"
        f"Email #{obs_dict['step_number'] + 1} of {total}:\n"
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body:\n{email['body']}\n\n"
        "Respond with JSON only."
    )

# ---------------------------------------------------------------------------
# Run one task
# ---------------------------------------------------------------------------

def run_task(task_id: str) -> dict:
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    step_num = 0

    while True:
        obs_dict = obs.model_dump()

        # Call LLM via OpenAI client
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
            raw = response.choices[0].message.content
            # Strip markdown code fences if present
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            action_data = json.loads(raw.strip())
        except Exception as e:
            action_data = {
                "action_type": "triage",
                "priority": "normal",
                "category": "general",
                "reason": f"fallback: {e}",
            }

        # Build Action
        try:
            action = Action(**{k: v for k, v in action_data.items() if k in Action.model_fields})
        except Exception:
            action = Action(action_type="triage", priority="normal", category="general")

        result = env.step(action)

        # [STEP] log
        print(json.dumps({
            "type":     "[STEP]",
            "task_id":  task_id,
            "step":     step_num,
            "email_id": obs_dict["email"]["id"],
            "action":   action.model_dump(),
            "reward":   result.reward.value,
            "feedback": result.reward.feedback,
        }))
        sys.stdout.flush()

        step_num += 1

        if result.done:
            final_score = result.info.get("final_score", 0.0)
            passed      = result.info.get("passed", False)
            return {
                "task_id":     task_id,
                "final_score": final_score,
                "passed":      passed,
            }

        obs = result.observation

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    task_ids = list(TASKS.keys())

    # [START]
    print(json.dumps({
        "type":   "[START]",
        "model":  MODEL_NAME,
        "tasks":  task_ids,
    }))
    sys.stdout.flush()

    results = []
    for task_id in task_ids:
        result = run_task(task_id)
        results.append(result)

    avg_score = sum(r["final_score"] for r in results) / len(results)

    # [END]
    print(json.dumps({
        "type":        "[END]",
        "results":     results,
        "avg_score":   round(avg_score, 4),
    }))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
