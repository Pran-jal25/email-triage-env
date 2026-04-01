"""
Baseline inference script for EmailTriageEnv.

Uses the OpenAI API to run a model against all 3 tasks and reports scores.

Usage:
    export OPENAI_API_KEY=sk-...
    python baseline.py [--model gpt-4o-mini] [--task all|easy_triage|medium_triage|hard_triage]
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Any, Dict, List

from openai import OpenAI

from triage_env import EmailTriageEnv, Action


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert customer support triage agent.
You will be shown one email at a time and must decide how to handle it.

Respond ONLY with a valid JSON object matching this schema:
{
  "action_type": "triage" | "respond" | "escalate" | "archive" | "skip",
  "priority": "urgent" | "high" | "normal" | "low",
  "category": "billing" | "technical" | "general" | "spam" | "complaint" | "request",
  "response_text": "<your reply to the customer, if responding>",
  "escalate_to": "billing_team" | "engineering_team" | "customer_success" | null,
  "reason": "<brief reason for your decision>"
}

Rules:
- Always set priority and category.
- Use action_type="archive" for spam.
- Use action_type="escalate" for issues requiring specialist teams.
- Use action_type="respond" when the customer needs a direct reply.
- Use action_type="triage" when just classifying without responding.
- Never skip urgent emails.
"""


def build_user_prompt(obs_dict: Dict[str, Any]) -> str:
    email = obs_dict["email"]
    return (
        f"Task: {obs_dict['task_description']}\n\n"
        f"Email #{obs_dict['step_number'] + 1} of {obs_dict['inbox_remaining'] + obs_dict['step_number']}:\n"
        f"From: {email['sender']}\n"
        f"Subject: {email['subject']}\n"
        f"Body:\n{email['body']}\n\n"
        "Respond with JSON only."
    )


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def run_task(client: OpenAI, model: str, task_id: str) -> Dict[str, Any]:
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    total_reward = 0.0
    steps = []
    step_count = 0

    print(f"\n{'='*60}")
    print(f"Task: {task_id}")
    print(f"{'='*60}")

    while True:
        obs_dict = obs.model_dump()
        user_msg = build_user_prompt(obs_dict)

        # Call the model
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw_json = response.choices[0].message.content
            action_data = json.loads(raw_json)
        except Exception as e:
            print(f"  [Step {step_count}] Model error: {e}. Using fallback action.")
            action_data = {
                "action_type": "triage",
                "priority": "normal",
                "category": "general",
                "reason": "fallback due to error",
            }

        # Parse action (ignore unknown fields gracefully)
        try:
            action = Action(**{k: v for k, v in action_data.items() if k in Action.model_fields})
        except Exception as e:
            print(f"  [Step {step_count}] Action parse error: {e}. Using fallback.")
            action = Action(action_type="triage", priority="normal", category="general")

        result = env.step(action)
        total_reward += result.reward.value
        step_count += 1

        print(
            f"  Step {step_count}: email={obs_dict['email']['id']} | "
            f"action={action.action_type} | priority={action.priority} | "
            f"category={action.category} | reward={result.reward.value:.3f} | "
            f"{result.reward.feedback}"
        )

        steps.append({
            "email_id": obs_dict["email"]["id"],
            "action": action.model_dump(),
            "reward": result.reward.value,
            "feedback": result.reward.feedback,
        })

        if result.done:
            final_score = result.info.get("final_score", 0.0)
            passed = result.info.get("passed", False)
            print(f"\n  Final score: {final_score:.4f} | Passed: {passed}")
            return {
                "task_id": task_id,
                "final_score": final_score,
                "passed": passed,
                "total_reward": round(total_reward, 4),
                "steps": steps,
            }

        obs = result.observation


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="EmailTriageEnv baseline runner")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument(
        "--task",
        default="all",
        choices=["all", "easy_triage", "medium_triage", "hard_triage"],
        help="Which task(s) to run",
    )
    parser.add_argument("--output", default=None, help="Save results to JSON file")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    tasks = (
        ["easy_triage", "medium_triage", "hard_triage"]
        if args.task == "all"
        else [args.task]
    )

    results: List[Dict] = []
    for task_id in tasks:
        result = run_task(client, args.model, task_id)
        results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print(f"BASELINE RESULTS — model: {args.model}")
    print(f"{'='*60}")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  {r['task_id']:<20} score={r['final_score']:.4f}  [{status}]")

    avg = sum(r["final_score"] for r in results) / len(results)
    print(f"\n  Average score: {avg:.4f}")

    if args.output:
        with open(args.output, "w") as f:
            json.dump({"model": args.model, "results": results, "average_score": avg}, f, indent=2)
        print(f"\n  Results saved to {args.output}")


if __name__ == "__main__":
    main()
