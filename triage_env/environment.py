"""
EmailTriageEnv — OpenEnv-compliant environment.

API:
    env = EmailTriageEnv(task_id="easy_triage")
    obs  = env.reset()
    result = env.step(action)
    state = env.state()
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional

from .models import (
    Action, Email, EnvState, Observation, Reward, StepResult
)
from .tasks import TASKS, grade_step
from .data import EMAIL_INDEX


class EmailTriageEnv:
    """
    Simulates a customer support inbox triage workflow.

    The agent processes emails one at a time, deciding how to handle each:
    - triage: assign priority + category
    - escalate: route to a specialist team
    - respond: write a reply
    - archive: remove from inbox (e.g. spam)
    - skip: defer (penalized for urgent emails)
    """

    VALID_TASK_IDS = list(TASKS.keys())

    def __init__(self, task_id: str = "easy_triage"):
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id '{task_id}'. Choose from: {self.VALID_TASK_IDS}")
        self.task_id = task_id
        self._task = TASKS[task_id]
        self._email_ids: List[str] = list(self._task["email_ids"])
        self._step: int = 0
        self._done: bool = False
        self._cumulative_reward: float = 0.0
        self._actions_taken: List[Dict[str, Any]] = []
        self._current_email_index: int = 0

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(self) -> Observation:
        """Reset environment to initial state and return first observation."""
        self._step = 0
        self._done = False
        self._cumulative_reward = 0.0
        self._actions_taken = []
        self._current_email_index = 0
        return self._make_observation()

    def step(self, action: Action) -> StepResult:
        """
        Process one action against the current email.

        Returns StepResult(observation, reward, done, info).
        observation is None when done=True.
        """
        if self._done:
            return StepResult(
                observation=None,
                reward=Reward(value=0.0, feedback="Episode already finished."),
                done=True,
                info={"warning": "step() called after episode ended"},
            )

        current_email_id = self._email_ids[self._current_email_index]
        reward = grade_step(current_email_id, action, self.task_id)

        self._cumulative_reward += reward.value
        self._actions_taken.append({
            "step": self._step,
            "email_id": current_email_id,
            "action": action.model_dump(),
            "reward": reward.value,
        })

        self._step += 1
        self._current_email_index += 1

        done = self._current_email_index >= len(self._email_ids)
        self._done = done

        next_obs = None if done else self._make_observation()

        score = self._compute_final_score() if done else None

        return StepResult(
            observation=next_obs,
            reward=reward,
            done=done,
            info={
                "step": self._step,
                "email_id": current_email_id,
                "reward_breakdown": reward.breakdown,
                "feedback": reward.feedback,
                **({"final_score": score, "passed": score >= self._task["passing_score"]} if done else {}),
            },
        )

    def state(self) -> EnvState:
        """Return current environment state snapshot."""
        score = self._compute_final_score() if self._done else (
            self._cumulative_reward / max(self._step, 1)
        )
        return EnvState(
            task_id=self.task_id,
            step=self._step,
            total_steps=len(self._email_ids),
            cumulative_reward=round(self._cumulative_reward, 4),
            actions_taken=self._actions_taken,
            done=self._done,
            score=round(score, 4),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_observation(self) -> Observation:
        email_id = self._email_ids[self._current_email_index]
        raw = EMAIL_INDEX[email_id]
        email = Email(
            id=raw["id"],
            subject=raw["subject"],
            body=raw["body"],
            sender=raw["sender"],
            timestamp=raw["timestamp"],
            metadata=raw.get("metadata", {}),
        )
        return Observation(
            email=email,
            inbox_remaining=len(self._email_ids) - self._current_email_index,
            step_number=self._step,
            task_id=self.task_id,
            task_description=self._task["description"],
            context={
                "difficulty": self._task["difficulty"],
                "passing_score": self._task["passing_score"],
            },
        )

    def _compute_final_score(self) -> float:
        if not self._actions_taken:
            return 0.0
        total = sum(a["reward"] for a in self._actions_taken)
        # Normalize to [0, 1] — raw rewards are in [-1, 1]
        n = len(self._actions_taken)
        normalized = (total / n + 1.0) / 2.0
        return round(normalized, 4)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @classmethod
    def list_tasks(cls) -> Dict[str, Any]:
        return {tid: {k: v for k, v in t.items() if k != "email_ids"} for tid, t in TASKS.items()}
