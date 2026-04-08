"""
Hugging Face Spaces entry point.
FastAPI handles OpenEnv REST endpoints.
Gradio UI mounted at /ui — single uvicorn server, no port conflicts.
"""
from __future__ import annotations
import json
import os
from typing import Optional

import gradio as gr
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

# ---------------------------------------------------------------------------
# FastAPI + OpenEnv REST endpoints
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
    return {"status": "healthy"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket session for persistent environment interaction."""
    import json
    await websocket.accept()
    env = None
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            cmd = msg.get("command")

            if cmd == "reset":
                task_id = msg.get("task_id", "easy_triage")
                if task_id not in TASKS:
                    await websocket.send_text(json.dumps({"error": f"Unknown task_id '{task_id}'"}))
                    continue
                env = EmailTriageEnv(task_id=task_id)
                obs = env.reset()
                await websocket.send_text(json.dumps({"observation": obs.model_dump()}))

            elif cmd == "step":
                if env is None:
                    await websocket.send_text(json.dumps({"error": "Call reset first"}))
                    continue
                action = Action(**{k: v for k, v in msg.items() if k in Action.model_fields})
                result = env.step(action)
                await websocket.send_text(json.dumps(result.model_dump()))

            elif cmd == "state":
                if env is None:
                    await websocket.send_text(json.dumps({"error": "Call reset first"}))
                    continue
                await websocket.send_text(json.dumps(env.state().model_dump()))

    except WebSocketDisconnect:
        pass


@app.get("/api/tasks")
def list_tasks():
    return {
        tid: {
            "difficulty": t["difficulty"],
            "description": t["description"],
            "n_emails": len(t["email_ids"]),
            "passing_score": t["passing_score"],
        }
        for tid, t in TASKS.items()
    }


@app.post("/api/reset")
@app.post("/reset")
def reset(req: Optional[ResetRequest] = None):
    global _env, _obs
    task_id = (req.task_id if req else None) or "easy_triage"
    if task_id not in TASKS:
        raise HTTPException(status_code=400, detail=f"Unknown task_id '{task_id}'")
    _env = EmailTriageEnv(task_id=task_id)
    _obs = _env.reset()
    return JSONResponse(content={"status": "ok", "task_id": task_id, **_obs.model_dump()})


@app.post("/api/step")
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


@app.get("/api/state")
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
    return _fmt(obs), "", "Task started. Submit your action below."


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
    info = (
        f"Reward: {result.reward.value:.3f} | {result.reward.feedback}\n"
        f"Breakdown: {json.dumps(result.reward.breakdown, indent=2)}"
    )
    if result.done:
        score = result.info.get("final_score", 0.0)
        passed = result.info.get("passed", False)
        _ui["env"] = None
        return "", info, f"Done! Score: {score:.4f} | {'PASSED' if passed else 'FAILED'}"
    _ui["obs"] = result.observation
    return _fmt(result.observation), info, "Action submitted. Next email loaded."


def _fmt(obs) -> str:
    if obs is None:
        return ""
    e = obs.email
    return (
        f"Email {obs.step_number + 1} | Remaining: {obs.inbox_remaining}\n"
        f"{'─'*50}\n"
        f"From:    {e.sender}\n"
        f"Subject: {e.subject}\n\n"
        f"{e.body}"
    )


def show_tasks():
    lines = []
    for tid, t in TASKS.items():
        lines.append(f"[{t['difficulty'].upper()}] {tid}")
        lines.append(f"  {t['description']}")
        lines.append(f"  Emails: {len(t['email_ids'])} | Passing score: {t['passing_score']}")
        lines.append("")
    return "\n".join(lines)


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
            at = gr.Dropdown(
                choices=["triage", "respond", "escalate", "archive", "skip"],
                value="triage", label="Action Type",
            )
            pr = gr.Dropdown(
                choices=["urgent", "high", "normal", "low"],
                value="normal", label="Priority",
            )
            cat = gr.Dropdown(
                choices=["billing", "technical", "general", "spam", "complaint", "request"],
                value="general", label="Category",
            )

        with gr.Row():
            esc = gr.Dropdown(
                choices=["", "billing_team", "engineering_team", "customer_success"],
                value="", label="Escalate To (optional)",
            )
            rsn = gr.Textbox(label="Reason (optional)", lines=1)

        rsp = gr.Textbox(label="Response Text (optional)", lines=3)
        submit_btn = gr.Button("Submit Action", variant="secondary")
        reward_display = gr.Textbox(label="Reward & Feedback", lines=5, interactive=False)

        start_btn.click(
            start_task, inputs=[task_dropdown],
            outputs=[email_display, reward_display, status_box]
        )
        submit_btn.click(
            submit_action,
            inputs=[at, pr, cat, rsp, esc, rsn],
            outputs=[email_display, reward_display, status_box],
        )

    with gr.Tab("Tasks"):
        gr.Textbox(value=show_tasks(), label="Available Tasks", lines=15, interactive=False)


# Mount Gradio at root /
app = gr.mount_gradio_app(app, demo, path="/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
        workers=1,
    )
