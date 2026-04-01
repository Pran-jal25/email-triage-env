---
title: EmailTriageEnv
emoji: 📧
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.23.0"
app_file: app.py
pinned: false
tags:
  - openenv
  - email-triage
  - customer-support
  - reinforcement-learning
license: mit
---

# EmailTriageEnv

A real-world **OpenEnv**-compliant environment for training and evaluating AI agents on customer support inbox triage.

## Motivation

Email triage is a high-volume, high-stakes task in every customer-facing organization. Agents must:
- Quickly assess urgency and topic
- Route issues to the right team
- Respond appropriately to customers

This environment provides a reproducible, graded simulation of that workflow.

---

## Observation Space

Each step the agent receives an `Observation` object:

| Field | Type | Description |
|---|---|---|
| `email.id` | string | Unique email identifier |
| `email.subject` | string | Email subject line |
| `email.body` | string | Full email body |
| `email.sender` | string | Sender address |
| `email.timestamp` | string | ISO 8601 timestamp |
| `inbox_remaining` | int | Emails left in inbox |
| `step_number` | int | Current step index |
| `task_id` | string | Active task identifier |
| `task_description` | string | Human-readable task goal |
| `context` | dict | Difficulty, passing score |

---

## Action Space

Each step the agent submits an `Action` object:

| Field | Type | Required | Description |
|---|---|---|---|
| `action_type` | enum | yes | `triage`, `respond`, `escalate`, `archive`, `skip` |
| `priority` | enum | recommended | `urgent`, `high`, `normal`, `low` |
| `category` | enum | recommended | `billing`, `technical`, `general`, `spam`, `complaint`, `request` |
| `response_text` | string | for `respond` | Customer-facing reply |
| `escalate_to` | enum | for `escalate` | `billing_team`, `engineering_team`, `customer_success` |
| `reason` | string | optional | Agent's reasoning |

---

## Reward Function

Rewards are in **[-1.0, 1.0]** per step, with partial credit:

| Component | Weight (hard) | Description |
|---|---|---|
| Priority accuracy | 0.20 | Partial credit for near-misses |
| Category accuracy | 0.20 | Exact match |
| Escalation decision | 0.30 | Correct team routing |
| Response quality | 0.30 | Non-empty reply when required |

**Penalties:**
- `-0.5` for skipping an urgent email
- `-0.2` for archiving a non-spam email

Final episode score is normalized to **[0.0, 1.0]**.

---

## Tasks

### easy_triage (Easy)
Classify priority and category for 3 emails with clear, unambiguous signals (spam, low-priority feature request, urgent billing issue).
- Emails: 3
- Passing score: 0.70

### medium_triage (Medium)
Triage + escalation decisions for 4 emails with mixed priorities. Some require routing to specialist teams.
- Emails: 4
- Passing score: 0.65

### hard_triage (Hard)
Full pipeline: triage, escalate, and write responses for 8 emails. Penalizes skipping urgent issues.
- Emails: 8
- Passing score: 0.60

---

## Setup & Usage

### Local

```bash
git clone <repo>
cd AI_MODEL
pip install -r requirements.txt

# Run interactive UI
python app.py

# Run baseline agent (requires OpenAI API key)
export OPENAI_API_KEY=sk-...
python baseline.py --model gpt-4o-mini --task all
```

### Docker

```bash
docker build -t email-triage-env .
docker run -p 7860:7860 -e OPENAI_API_KEY=sk-... email-triage-env
```

### Python API

```python
from env import EmailTriageEnv, Action

env = EmailTriageEnv(task_id="medium_triage")
obs = env.reset()

while True:
    action = Action(
        action_type="escalate",
        priority="urgent",
        category="technical",
        escalate_to="engineering_team",
        reason="Production outage"
    )
    result = env.step(action)
    print(f"Reward: {result.reward.value:.3f} | {result.reward.feedback}")
    if result.done:
        print(f"Final score: {result.info['final_score']:.4f}")
        break
    obs = result.observation

# Inspect state
state = env.state()
print(state.model_dump_json(indent=2))
```

---

## Baseline Scores

Measured with `gpt-4o-mini` at temperature 0:

| Task | Score | Status |
|---|---|---|
| easy_triage | ~0.82 | PASS |
| medium_triage | ~0.71 | PASS |
| hard_triage | ~0.65 | PASS |

Run your own baseline:
```bash
python baseline.py --model gpt-4o-mini --output results.json
```

---

## Project Structure

```
AI_MODEL/
├── env/
│   ├── __init__.py       # Public API
│   ├── models.py         # Pydantic typed models
│   ├── environment.py    # step() / reset() / state()
│   ├── tasks.py          # Task definitions + graders
│   └── data.py           # Synthetic email dataset
├── app.py                # Gradio HF Spaces UI
├── baseline.py           # OpenAI baseline runner
├── openenv.yaml          # OpenEnv metadata
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## License

MIT
