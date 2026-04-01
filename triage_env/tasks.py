"""
Task definitions and programmatic graders for the Email Triage environment.

Tasks:
  easy_triage   - Classify priority + category for 3 emails with obvious signals
  medium_triage - Triage + decide escalation for 4 mixed emails
  hard_triage   - Full pipeline: triage, escalate, respond for 8 emails
"""
from __future__ import annotations
from typing import Any, Dict, List, Tuple

from .models import Action, Email, Reward
from .data import EMAIL_INDEX


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

PRIORITY_DISTANCE = {
    ("urgent", "urgent"): 0,
    ("urgent", "high"): 1,
    ("urgent", "normal"): 2,
    ("urgent", "low"): 3,
    ("high", "urgent"): 1,
    ("high", "high"): 0,
    ("high", "normal"): 1,
    ("high", "low"): 2,
    ("normal", "urgent"): 2,
    ("normal", "high"): 1,
    ("normal", "normal"): 0,
    ("normal", "low"): 1,
    ("low", "urgent"): 3,
    ("low", "high"): 2,
    ("low", "normal"): 1,
    ("low", "low"): 0,
}


def _priority_score(predicted: str, actual: str) -> float:
    """Partial credit based on how far off the priority is."""
    dist = PRIORITY_DISTANCE.get((predicted, actual), 3)
    return max(0.0, 1.0 - dist * 0.33)


def _category_score(predicted: str, actual: str) -> float:
    return 1.0 if predicted == actual else 0.0


def _escalation_score(action: Action, ground_truth: Dict) -> float:
    should = ground_truth.get("should_escalate", False)
    did = action.action_type == "escalate"
    if should and did:
        # Bonus for correct team
        correct_team = ground_truth.get("escalate_to", "")
        team_match = 0.5 if action.escalate_to == correct_team else 0.0
        return 0.5 + team_match
    if not should and not did:
        return 1.0
    # Wrong escalation decision
    return 0.0


def _response_quality_score(action: Action, ground_truth: Dict) -> float:
    """Heuristic: penalize empty responses when required, reward non-empty."""
    requires = ground_truth.get("requires_response", False)
    has_response = bool(action.response_text and len(action.response_text.strip()) > 20)
    if requires and has_response:
        return 1.0
    if requires and not has_response:
        return 0.0
    if not requires and has_response:
        return 0.5  # responded when not needed — minor penalty
    return 1.0  # correctly skipped response


# ---------------------------------------------------------------------------
# Per-step grader
# ---------------------------------------------------------------------------

def grade_step(
    email_id: str,
    action: Action,
    task_id: str,
) -> Reward:
    """
    Grade a single action against the email's ground truth.
    Returns a Reward with value in [-1, 1] and breakdown.
    """
    email_data = EMAIL_INDEX[email_id]
    gt = email_data["ground_truth"]

    breakdown: Dict[str, float] = {}
    penalty = 0.0

    # --- Priority score (all tasks) ---
    if action.priority:
        p_score = _priority_score(action.priority, gt["priority"])
    else:
        p_score = 0.0  # no priority given
    breakdown["priority"] = p_score

    # --- Category score (all tasks) ---
    if action.category:
        c_score = _category_score(action.category, gt["category"])
    else:
        c_score = 0.0
    breakdown["category"] = c_score

    # --- Escalation score (medium + hard) ---
    if task_id in ("medium_triage", "hard_triage"):
        e_score = _escalation_score(action, gt)
        breakdown["escalation"] = e_score
    else:
        e_score = None

    # --- Response quality (hard only) ---
    if task_id == "hard_triage":
        r_score = _response_quality_score(action, gt)
        breakdown["response"] = r_score
    else:
        r_score = None

    # --- Penalty: skip on urgent email ---
    if action.action_type == "skip" and gt["priority"] == "urgent":
        penalty = -0.5
        breakdown["skip_penalty"] = penalty

    # --- Penalty: archive without reading spam check ---
    if action.action_type == "archive" and gt["category"] != "spam":
        penalty = min(penalty - 0.2, -0.2)
        breakdown["archive_penalty"] = -0.2

    # --- Weighted aggregate ---
    weights: Dict[str, float] = {"priority": 0.4, "category": 0.4}
    if e_score is not None:
        weights = {"priority": 0.3, "category": 0.3, "escalation": 0.4}
    if r_score is not None:
        weights = {"priority": 0.2, "category": 0.2, "escalation": 0.3, "response": 0.3}

    raw = sum(breakdown.get(k, 0.0) * w for k, w in weights.items())
    value = max(-1.0, min(1.0, raw + penalty))

    feedback_parts = []
    if p_score < 0.5:
        feedback_parts.append(f"Priority mismatch (predicted={action.priority}, actual={gt['priority']})")
    if c_score < 1.0:
        feedback_parts.append(f"Category mismatch (predicted={action.category}, actual={gt['category']})")
    if e_score is not None and e_score < 0.5:
        feedback_parts.append("Escalation decision incorrect")
    if r_score is not None and r_score < 0.5:
        feedback_parts.append("Response missing or too short")
    if penalty < 0:
        feedback_parts.append(f"Penalty applied: {penalty:.2f}")

    return Reward(
        value=round(value, 4),
        partial_credit=round(raw, 4),
        penalty=round(penalty, 4),
        breakdown=breakdown,
        feedback="; ".join(feedback_parts) if feedback_parts else "Good job!",
    )


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------

TASKS: Dict[str, Dict[str, Any]] = {
    "easy_triage": {
        "description": (
            "Classify the priority and category of each email. "
            "Emails have clear, unambiguous signals. "
            "Actions: triage (set priority + category) or archive (for spam)."
        ),
        "difficulty": "easy",
        "email_ids": ["e003", "e006", "e001"],
        "max_steps": 3,
        "passing_score": 0.7,
    },
    "medium_triage": {
        "description": (
            "Triage each email AND decide whether to escalate. "
            "Emails have mixed priorities and some require escalation to specific teams. "
            "Actions: triage, escalate, respond, archive."
        ),
        "difficulty": "medium",
        "email_ids": ["e004", "e002", "e008", "e005"],
        "max_steps": 4,
        "passing_score": 0.65,
    },
    "hard_triage": {
        "description": (
            "Full email pipeline: triage priority/category, escalate when needed, "
            "and write a response for emails that require one. "
            "8 emails with varying urgency. Penalizes skipping urgent emails. "
            "Actions: triage, escalate, respond, archive, skip."
        ),
        "difficulty": "hard",
        "email_ids": ["e001", "e002", "e003", "e004", "e005", "e006", "e007", "e008"],
        "max_steps": 8,
        "passing_score": 0.6,
    },
}
