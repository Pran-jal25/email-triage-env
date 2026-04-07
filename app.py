"""
Hugging Face Spaces entry point.

Exposes:
  POST /reset        — OpenEnv reset endpoint
  POST /step         — OpenEnv step endpoint
  GET  /state        — OpenEnv state endpoint
  GET  /health       — health check (returns 200)
  /                  — Gradio UI (mounted at root)
"""
from __future__ import annotations
import json
import os
from typing import Any, Dict, Optional

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

# ---------------------------------------------------------------------------
# FastAPI app + shared env state
# ---------------------------------------------------------------------------

app = FastAPI()

_env: Optional[EmailTriageEnv] = None
_obs = None


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    task_id: str = "easy_triage"


class StepRequest(BaseModel):
    action_type: str
    priority: Optional[str] = None
    category: Optional[str] = None
    response_text: Optional[str] = None
    escalate_to: Optional[str] = None
    reason: Optional[str] = None


# ---------------------------------------------------------------------------
# OpenEnv REST endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(req: ResetRequest = None):
    global _env, _obs
    task_id = (req.task_id if req else None) or "easy_triage"
    if task_id not in TASKS:
        raise HTTPException(status_code=400, detail=f"Unknown task_id '{task_id}'")
    _env = EmailTriageEnv(task_id=task_id)
    _obs = _env.reset()
    return JSONResponse(content=_obs.model_dump())


@app.post("/step")
def step(req: StepRequest):
    global _obs
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first")
    action = Action(
        action_type=req.action_type,
        priority=req.priority,
        category=req.category,
        response_text=req.response_text,
        escalate_to=req.escalate_to,
        reason=req.reason,
    )
    result = _env.step(action)
    _obs = result.observation
    return JSONResponse(content=result.model_dump())


@app.get("/state")
def state():
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first")
    return JSONResponse(content=_env.state().model_dump())


# ---------------------------------------------------------------------------
# Gradio UI helpers
# ---------------------------------------------------------------------------

_ui_state: dict = {"env": None, "obs": None}


def start_task(task_id: str):
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    _ui_state["env"] = env
    _ui_state["obs"] = obs
    return _format_obs(obs), "", "Task started. Submit your action below."


def submit_action(action_type, priority, category, response_text, escalate_to, reason):
    env = _ui_state.get("env")
    obs = _ui_state.get("obs")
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
        _ui_state["env"] = None
        _ui_state["obs"] = None
        return "", reward_info, f"Episode done! Final score: {score:.4f} | {'PASSED' if passed else 'FAILED'}"
    _ui_state["obs"] = result.observation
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
                choices=list(TASKS.keys()), value="easy_triage", label="Select Task"
            )
            start_btn = gr.Button("Start Task", variant="primary")

        email_display = gr.Textbox(label="Current Email", lines=8, interactive=False)
        status_box = gr.Textbox(label="Status", interactive=False)

        with gr.Row():
            action_type = gr.Dropdown(
                choices=["triage", "respond", "escalate", "archive", "skip"],
                value="triage", label="Action Type",
            )
            priority = gr.Dropdown(
                choices=["urgent", "high", "normal", "low"],
                value="normal", label="Priority",
            )
            category = gr.Dropdown(
                choices=["billing", "technical", "general", "spam", "complaint", "request"],
                value="general", label="Category",
            )

        with gr.Row():
            escalate_to = gr.Dropdown(
                choices=["", "billing_team", "engineering_team", "customer_success"],
                value="", label="Escalate To (optional)",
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
            value='curl -X POST https://your-space.hf.space/reset \\\n  -H "Content-Type: application/json" \\\n  -d \'{"task_id": "easy_triage"}\'',
            label="REST API Example",
        )


# Mount Gradio onto FastAPI (Gradio must NOT launch its own server)
app = gr.mount_gradio_app(app, demo, path="/")

# ---------------------------------------------------------------------------
# Entry point — single uvicorn server on 7860, no second Gradio server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
        workers=1,
    )
