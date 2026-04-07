"""
Hugging Face Spaces entry point.

Single uvicorn server on port 7860.
FastAPI handles OpenEnv REST endpoints.
Gradio UI mounted at /ui (no separate Gradio server).
"""
from __future__ import annotations
import json
import os
from typing import Optional

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

# Tell Gradio NOT to launch its own server
os.environ["GRADIO_SERVER_PORT"] = "7860"
os.environ["GRADIO_SERVER_NAME"] = "0.0.0.0"

# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(title="EmailTriageEnv")

_env: Optional[EmailTriageEnv] = None
_obs = None


class ResetRequest(BaseModel):
    task_id: str = "easy_triage"


class StepRequest(BaseModel):
    action_type: str
    priority: Optional[str] = None
    category: Optional[str] = None
    response_text: Optional[str] = None
    escalate_to: Optional[str] = None
    reason: Optional[str] = None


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
# Gradio UI
# ---------------------------------------------------------------------------

_ui: dict = {"env": None, "obs": None}


def start_task(task_id: str):
    env = EmailTriageEnv(task_id=task_id)
    obs = env.reset()
    _ui["env"] = env
    _ui["obs"] = obs
    return _fmt(obs), "", "Task started."


def submit_action(action_type, priority, category, response_text, escalate_to, reason):
    env = _ui.get("env")
    if env is None:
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
    info = f"Reward: {result.reward.value:.3f} | {result.reward.feedback}"
    if result.done:
        score = result.info.get("final_score", 0.0)
        passed = result.info.get("passed", False)
        _ui["env"] = None
        return "", info, f"Done! Score: {score:.4f} | {'PASSED' if passed else 'FAILED'}"
    _ui["obs"] = result.observation
    return _fmt(result.observation), info, "Submitted."


def _fmt(obs) -> str:
    if obs is None:
        return ""
    e = obs.email
    return f"Email {obs.step_number+1} | Remaining: {obs.inbox_remaining}\n{'─'*40}\nFrom: {e.sender}\nSubject: {e.subject}\n\n{e.body}"


with gr.Blocks(title="EmailTriageEnv") as demo:
    gr.Markdown("# EmailTriageEnv — OpenEnv")
    with gr.Tab("Demo"):
        with gr.Row():
            td = gr.Dropdown(choices=list(TASKS.keys()), value="easy_triage", label="Task")
            sb = gr.Button("Start", variant="primary")
        email_box = gr.Textbox(label="Email", lines=8, interactive=False)
        status = gr.Textbox(label="Status", interactive=False)
        with gr.Row():
            at = gr.Dropdown(choices=["triage","respond","escalate","archive","skip"], value="triage", label="Action")
            pr = gr.Dropdown(choices=["urgent","high","normal","low"], value="normal", label="Priority")
            cat = gr.Dropdown(choices=["billing","technical","general","spam","complaint","request"], value="general", label="Category")
        with gr.Row():
            esc = gr.Dropdown(choices=["","billing_team","engineering_team","customer_success"], value="", label="Escalate To")
            rsn = gr.Textbox(label="Reason", lines=1)
        rsp = gr.Textbox(label="Response Text", lines=3)
        sub = gr.Button("Submit Action")
        reward_box = gr.Textbox(label="Reward", lines=3, interactive=False)
        sb.click(start_task, inputs=[td], outputs=[email_box, reward_box, status])
        sub.click(submit_action, inputs=[at, pr, cat, rsp, esc, rsn], outputs=[email_box, reward_box, status])

# Mount Gradio at /ui — no separate server spawned
app = gr.mount_gradio_app(app, demo, path="/ui")


@app.get("/")
def root():
    return RedirectResponse(url="/ui")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
        workers=1,
    )
