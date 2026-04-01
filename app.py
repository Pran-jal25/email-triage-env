"""
Hugging Face Spaces entry point — Gradio UI for EmailTriageEnv.

Lets users interactively test the environment or run the baseline agent.
"""
from __future__ import annotations
import json
import os

import gradio as gr

from env import EmailTriageEnv, Action
from env.tasks import TASKS


# ---------------------------------------------------------------------------
# Interactive demo helpers
# ---------------------------------------------------------------------------

_env_state: dict = {"env": None, "obs": None}


def start_task(task_id: str):
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    _env_state["env"] = env
    _env_state["obs"] = obs
    return _format_obs(obs), "", "Task started. Submit your action below."


def submit_action(action_type, priority, category, response_text, escalate_to, reason):
    env = _env_state.get("env")
    obs = _env_state.get("obs")
    if env is None or obs is None:
        return "", "", "Please start a task first."

    action = Action(
        action_type=action_type,
        priority=priority or None,
        category=category or None,
        response_text=response_text or None,
        escalate_to=escalate_to or None,
        reason=reason or None,
    )

    result = env.step(action)
    reward_info = (
        f"Reward: {result.reward.value:.3f} | {result.reward.feedback}\n"
        f"Breakdown: {json.dumps(result.reward.breakdown, indent=2)}"
    )

    if result.done:
        score = result.info.get("final_score", 0.0)
        passed = result.info.get("passed", False)
        _env_state["env"] = None
        _env_state["obs"] = None
        return "", reward_info, f"Episode done! Final score: {score:.4f} | {'PASSED' if passed else 'FAILED'}"

    _env_state["obs"] = result.observation
    return _format_obs(result.observation), reward_info, "Action submitted. Next email loaded."


def _format_obs(obs) -> str:
    if obs is None:
        return ""
    e = obs.email
    return (
        f"Email {obs.step_number + 1} | Remaining: {obs.inbox_remaining}\n"
        f"{'─'*50}\n"
        f"From:    {e.sender}\n"
        f"Subject: {e.subject}\n"
        f"Body:\n{e.body}"
    )


def show_tasks():
    lines = []
    for tid, t in TASKS.items():
        lines.append(f"[{t['difficulty'].upper()}] {tid}")
        lines.append(f"  {t['description']}")
        lines.append(f"  Emails: {len(t['email_ids'])} | Passing score: {t['passing_score']}")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

with gr.Blocks(title="EmailTriageEnv — OpenEnv") as demo:
    gr.Markdown(
        """
# EmailTriageEnv
**A real-world OpenEnv environment for AI agent training.**

Simulate customer support inbox triage: classify priority, categorize emails,
escalate to the right team, and write responses. Three difficulty levels.
        """
    )

    with gr.Tab("Interactive Demo"):
        with gr.Row():
            task_dropdown = gr.Dropdown(
                choices=list(TASKS.keys()),
                value="easy_triage",
                label="Select Task",
            )
            start_btn = gr.Button("Start Task", variant="primary")

        email_display = gr.Textbox(label="Current Email", lines=8, interactive=False)
        status_box = gr.Textbox(label="Status", interactive=False)

        with gr.Row():
            action_type = gr.Dropdown(
                choices=["triage", "respond", "escalate", "archive", "skip"],
                value="triage",
                label="Action Type",
            )
            priority = gr.Dropdown(
                choices=["urgent", "high", "normal", "low"],
                value="normal",
                label="Priority",
            )
            category = gr.Dropdown(
                choices=["billing", "technical", "general", "spam", "complaint", "request"],
                value="general",
                label="Category",
            )

        with gr.Row():
            escalate_to = gr.Dropdown(
                choices=["", "billing_team", "engineering_team", "customer_success"],
                value="",
                label="Escalate To (optional)",
            )
            reason = gr.Textbox(label="Reason (optional)", lines=1)

        response_text = gr.Textbox(label="Response Text (optional)", lines=3)
        submit_btn = gr.Button("Submit Action", variant="secondary")
        reward_display = gr.Textbox(label="Reward & Feedback", lines=5, interactive=False)

        start_btn.click(start_task, inputs=[task_dropdown], outputs=[email_display, reward_display, status_box])
        submit_btn.click(
            submit_action,
            inputs=[action_type, priority, category, response_text, escalate_to, reason],
            outputs=[email_display, reward_display, status_box],
        )

    with gr.Tab("Task Descriptions"):
        gr.Textbox(value=show_tasks(), label="Available Tasks", lines=20, interactive=False)

    with gr.Tab("API Usage"):
        gr.Code(
            value="""from env import EmailTriageEnv, Action

env = EmailTriageEnv(task_id="easy_triage")
obs = env.reset()

while True:
    action = Action(
        action_type="triage",
        priority="urgent",
        category="billing",
        reason="Payment issue with urgency signals"
    )
    result = env.step(action)
    print(f"Reward: {result.reward.value:.3f} | {result.reward.feedback}")
    if result.done:
        print(f"Final score: {result.info['final_score']:.4f}")
        break
    obs = result.observation

# Check state at any time
state = env.state()
print(state.model_dump_json(indent=2))
""",
            language="python",
            label="Python API Example",
        )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
