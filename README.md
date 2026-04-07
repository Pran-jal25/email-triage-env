---
title: EmailTriageEnv
emoji: 📧
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.23.0"
app_file: app.py
pinned: false
license: mit
tags:
  - openenv
  - email-triage
  - customer-support
  - nlp
---

# EmailTriageEnv

A real-world OpenEnv environment simulating customer support inbox triage.

An AI agent processes emails one at a time, assigning priority and category,
deciding whether to escalate, and writing responses where needed.

## Tasks

| Task | Difficulty | Emails | Passing Score |
|------|-----------|--------|---------------|
| easy_triage | Easy | 3 | 0.70 |
| medium_triage | Medium | 4 | 0.65 |
| hard_triage | Hard | 8 | 0.60 |

## API

```python
from triage_env import EmailTriageEnv, Action

env = EmailTriageEnv(task_id="easy_triage")
obs = env.reset()

while True:
    action = Action(action_type="triage", priority="urgent", category="billing")
    result = env.step(action)
    if result.done:
        print(f"Final score: {result.info['final_score']:.4f}")
        break
    obs = result.observation
```

## Running inference

```bash
export API_BASE_URL=https://api-inference.huggingface.co/v1
export MODEL_NAME=nvidia/Llama-3.1-Nemotron-70B-Instruct-HF
export HF_TOKEN=hf_...
python inference.py
```
