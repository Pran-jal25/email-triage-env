"""
Hugging Face Spaces entry point — pure FastAPI, no Gradio dependency.

OpenEnv REST API:
  GET  /          — health check
  GET  /health    — health check
  POST /reset     — reset environment, returns first observation
  POST /step      — take action, returns StepResult
  GET  /state     — current environment state
  GET  /tasks     — list available tasks
"""
from __future__ import annotations
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel

from triage_env import EmailTriageEnv, Action
from triage_env.tasks import TASKS

app = FastAPI(title="EmailTriageEnv — OpenEnv")

# ---------------------------------------------------------------------------
# Shared env state
# ---------------------------------------------------------------------------

_env: Optional[EmailTriageEnv] = None
_obs = None


# ---------------------------------------------------------------------------
# Request schemas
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
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def root():
    tasks_html = "".join(
        f"<li><b>{tid}</b> — {t['difficulty']} — {len(t['email_ids'])} emails</li>"
        for tid, t in TASKS.items()
    )
    return f"""
    <html><body style="font-family:sans-serif;max-width:600px;margin:40px auto">
    <h1>EmailTriageEnv</h1>
    <p>OpenEnv-compliant email triage environment.</p>
    <h3>Tasks</h3><ul>{tasks_html}</ul>
    <h3>API</h3>
    <ul>
      <li><code>POST /reset</code> — start episode</li>
      <li><code>POST /step</code> — submit action</li>
      <li><code>GET /state</code> — current state</li>
      <li><code>GET /tasks</code> — list tasks</li>
    </ul>
    </body></html>
    """


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tasks")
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
