"""
Force push all files directly to HF Space, bypassing git cache.
Usage: python force_push.py --token hf_YOUR_TOKEN
"""
import argparse
import os
from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument("--token", required=True)
parser.add_argument("--username", default="Pranjal-2504")
parser.add_argument("--space", default="email-triage-env")
args = parser.parse_args()

REPO_ID = f"{args.username}/{args.space}"
api = HfApi(token=args.token)

folder = os.path.dirname(os.path.abspath(__file__))

api.upload_folder(
    folder_path=folder,
    repo_id=REPO_ID,
    repo_type="space",
    ignore_patterns=["*.pyc", ".git/*", "__pycache__/*", "force_push.py", "triage_env/__pycache__/*"],
)

print(f"Done: https://huggingface.co/spaces/{REPO_ID}")
