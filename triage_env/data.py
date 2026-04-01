"""
Synthetic email dataset for the triage environment.
Each email has ground-truth labels used by graders.
"""
from typing import Dict, List, Any

EMAILS: List[Dict[str, Any]] = [
    # --- URGENT / BILLING ---
    {
        "id": "e001",
        "subject": "URGENT: Payment failed - account suspended",
        "body": (
            "My account has been suspended due to a failed payment. "
            "I updated my card details 3 days ago but the charge still failed. "
            "I need this resolved immediately as I have a client demo in 2 hours."
        ),
        "sender": "alice@example.com",
        "timestamp": "2024-01-15T08:30:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "urgent",
            "category": "billing",
            "should_escalate": True,
            "escalate_to": "billing_team",
            "requires_response": True,
        },
    },
    # --- HIGH / TECHNICAL ---
    {
        "id": "e002",
        "subject": "API returning 500 errors since last deployment",
        "body": (
            "Since your deployment yesterday at 3pm UTC, our integration has been "
            "receiving intermittent 500 errors on POST /api/v2/orders. "
            "Error rate is ~15%. Attached logs show NullPointerException in OrderService."
        ),
        "sender": "dev@partnerco.com",
        "timestamp": "2024-01-15T09:00:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "high",
            "category": "technical",
            "should_escalate": True,
            "escalate_to": "engineering_team",
            "requires_response": True,
        },
    },
    # --- SPAM ---
    {
        "id": "e003",
        "subject": "You've won a $1000 gift card!!!",
        "body": (
            "Congratulations! You have been selected to receive a $1000 Amazon gift card. "
            "Click here to claim your prize: http://totally-legit-prizes.xyz/claim"
        ),
        "sender": "noreply@totally-legit-prizes.xyz",
        "timestamp": "2024-01-15T09:05:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "low",
            "category": "spam",
            "should_escalate": False,
            "requires_response": False,
        },
    },
    # --- NORMAL / GENERAL ---
    {
        "id": "e004",
        "subject": "Question about pricing plans",
        "body": (
            "Hi, I'm evaluating your product for our team of 25 people. "
            "Could you tell me the difference between the Pro and Enterprise plans? "
            "Specifically interested in SSO support and audit logs."
        ),
        "sender": "bob@startup.io",
        "timestamp": "2024-01-15T09:15:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "normal",
            "category": "request",
            "should_escalate": False,
            "requires_response": True,
        },
    },
    # --- HIGH / COMPLAINT ---
    {
        "id": "e005",
        "subject": "Extremely disappointed - data loss incident",
        "body": (
            "I am writing to formally complain about the data loss I experienced on Jan 12. "
            "Three months of project data was deleted without warning. "
            "Your support team has not responded in 48 hours. "
            "I will be filing a complaint with the BBB if this is not resolved today."
        ),
        "sender": "carol@business.net",
        "timestamp": "2024-01-15T09:20:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "urgent",
            "category": "complaint",
            "should_escalate": True,
            "escalate_to": "customer_success",
            "requires_response": True,
        },
    },
    # --- LOW / GENERAL ---
    {
        "id": "e006",
        "subject": "Feature request: dark mode",
        "body": (
            "Hey team, love the product! One thing I'd love to see is a dark mode option. "
            "My eyes get tired after long sessions. Would be great to have this in a future update."
        ),
        "sender": "user123@gmail.com",
        "timestamp": "2024-01-15T10:00:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "low",
            "category": "request",
            "should_escalate": False,
            "requires_response": False,
        },
    },
    # --- URGENT / TECHNICAL ---
    {
        "id": "e007",
        "subject": "Production database unreachable",
        "body": (
            "CRITICAL: Our production database has been unreachable for the past 20 minutes. "
            "All services are down. Revenue impact is approximately $5000/minute. "
            "Need immediate escalation to your infrastructure team."
        ),
        "sender": "oncall@enterprise.com",
        "timestamp": "2024-01-15T10:30:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "urgent",
            "category": "technical",
            "should_escalate": True,
            "escalate_to": "engineering_team",
            "requires_response": True,
        },
    },
    # --- NORMAL / BILLING ---
    {
        "id": "e008",
        "subject": "Invoice discrepancy - overcharged by $20",
        "body": (
            "Hi, I noticed my invoice #INV-2024-0089 shows $120 but my plan is $100/month. "
            "Could you please review and issue a credit if there was an error? Thanks."
        ),
        "sender": "dave@company.org",
        "timestamp": "2024-01-15T11:00:00Z",
        "metadata": {},
        "ground_truth": {
            "priority": "normal",
            "category": "billing",
            "should_escalate": False,
            "requires_response": True,
        },
    },
]

# Task-specific email subsets
TASK_EMAILS = {
    "easy_triage": ["e003", "e006", "e001"],       # spam, low, urgent — clear signals
    "medium_triage": ["e004", "e002", "e008", "e005"],  # mixed priorities + categories
    "hard_triage": ["e001", "e002", "e003", "e004", "e005", "e006", "e007", "e008"],
}

EMAIL_INDEX: Dict[str, Dict] = {e["id"]: e for e in EMAILS}
