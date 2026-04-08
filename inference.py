"""
inference.py — OpenEnv submission inference script for EmailTriageEnv.

Required environment variables:
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier to use for inference.
    HF_TOKEN       Your Hugging Face / API key.
"""
from __future__ import annotations
import json
import os
import sys

from openai import OpenAI

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert customer support triage agent.
You will be shown one email at a time and must decide how to handle it.

DECISION RULES (follow strictly):
1. If the email is SPAM → action_type="archive", priority="low", category="spam"
2. If the email needs specialist help (billing issues, technical bugs, complaints with data loss) → action_type="escalate"
   - Billing/payment issues → escalate_to="billing_team"
   - Technical/API/infrastructure issues → escalate_to="engineering_team"
   - Serious complaints, data loss, BBB threats → escalate_to="customer_success"
3. If the email is a question or request that you can answer directly → action_type="respond", write a helpful response_text (at least 30 words)
4. Otherwise → action_type="triage"

PRIORITY RULES:
- "urgent": account suspended, production down, data loss, demo in hours, revenue impact
- "high": API errors, complaints, significant issues
- "normal": billing questions, general requests, pricing inquiries
- "low": feature requests, spam, non-urgent feedback

Respond ONLY with a valid JSON object — no markdown, no explanation:
{
  "action_type": "triage" | "respond" | "escalate" | "archive" | "skip",
  "priority": "urgent" | "high" | "normal" | "low",
  "category": "billing" | "technical" | "general" | "spam" | "complaint" | "request",
  "response_text": "<reply to customer if action_type is respond, else null>",
  "escalate_to": "billing_team" | "engineering_team" | "customer_success" | null,
  "reason": "<one sentence reason>"
}
"""


def build_user_prompt(obs_dict: dict) -> str:
    email = obs_dict["email"]
    total = obs_dict["inbox_remaining"] + obs_dict["step_number"]
    return (
        f"Task: {obs_dict['task_description']}\n\n"
        f"Email {obs_dict['step_number'] + 1} of {total}:\n"
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body:\n{email['body']}\n\n"
        "Reply with JSON only."
    )


# ---------------------------------------------------------------------------
# Run one task
# ---------------------------------------------------------------------------

def run_task(client: OpenAI, model_name: str, task_id: str) -> dict:
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    step_num = 0

    while True:
        obs_dict = obs.model_dump()

        try:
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
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            action_data = json.loads(raw.strip())
        except Exception as e:
            # Fallback: safe default action
            action_data = {
                "action_type": "triage",
                "priority": "normal",
                "category": "general",
                "reason": f"fallback due to error: {e}",
            }

        try:
            action = Action(**{k: v for k, v in action_data.items() if k in Action.model_fields})
        except Exception:
            action = Action(action_type="triage", priority="normal", category="general")

        result = env.step(action)

        print(
            f"[STEP] task={task_id} step={step_num} "
            f"email_id={obs_dict['email']['id']} "
            f"action={action.action_type} priority={action.priority} "
            f"category={action.category} reward={result.reward.value:.4f} "
            f"feedback={result.reward.feedback!r}",
            flush=True,
        )

        step_num += 1

        if result.done:
            final_score = result.info.get("final_score", 0.0)
            passed      = result.info.get("passed", False)
            return {
                "task_id":     task_id,
                "final_score": final_score,
                "passed":      passed,
                "steps":       step_num,
            }

        obs = result.observation


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    api_base_url = os.environ.get("API_BASE_URL", "").strip()
    model_name   = os.environ.get("MODEL_NAME", "").strip()
    # Validator injects API_KEY; fall back to HF_TOKEN for local testing
    api_key      = os.environ.get("API_KEY", os.environ.get("HF_TOKEN", "")).strip()

    if not api_base_url or not model_name or not api_key:
        missing = [k for k, v in {
            "API_BASE_URL": api_base_url,
            "MODEL_NAME":   model_name,
            "API_KEY":      api_key,
        }.items() if not v]
        print(f"[START] task=none model=none", flush=True)
        print(f"[END] task=none score=0.0 passed=False steps=0 error=missing:{','.join(missing)}", flush=True)
        sys.exit(0)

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
    try:
        main()
    except Exception as exc:
        print(f"[START] task=none model=none", flush=True)
        print(f"[END] task=none score=0.0 passed=False steps=0 error={exc}", flush=True)
        sys.exit(0)
