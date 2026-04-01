"""
Typed Pydantic models for the OpenEnv Email Triage environment.
"""
from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

Priority = Literal["urgent", "high", "normal", "low"]
Category = Literal["billing", "technical", "general", "spam", "complaint", "request"]
Action_Type = Literal["triage", "respond", "escalate", "archive", "skip"]


class Email(BaseModel):
    id: str
    subject: str
    body: str
    sender: str
    timestamp: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# OpenEnv core models
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    """What the agent sees at each step."""
    email: Email
    inbox_remaining: int
    step_number: int
    task_id: str
    task_description: str
    context: Dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    """What the agent can do."""
    action_type: Action_Type
    priority: Optional[Priority] = None
    category: Optional[Category] = None
    response_text: Optional[str] = None
    escalate_to: Optional[str] = None
    reason: Optional[str] = None


class Reward(BaseModel):
    """Reward signal with breakdown."""
    value: float = Field(ge=-1.0, le=1.0)
    partial_credit: float = Field(ge=0.0, le=1.0, default=0.0)
    penalty: float = Field(ge=-1.0, le=0.0, default=0.0)
    breakdown: Dict[str, float] = Field(default_factory=dict)
    feedback: str = ""


class StepResult(BaseModel):
    observation: Optional[Observation]
    reward: Reward
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class EnvState(BaseModel):
    task_id: str
    step: int
    total_steps: int
    cumulative_reward: float
    actions_taken: List[Dict[str, Any]] = Field(default_factory=list)
    done: bool
    score: float = 0.0
