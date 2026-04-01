"""
Deploy EmailTriageEnv to Hugging Face Spaces.

Usage:
    python deploy.py --username YOUR_HF_USERNAME --token YOUR_HF_TOKEN
    python deploy.py --username YOUR_HF_USERNAME --token YOUR_HF_TOKEN --space-name email-triage-env
"""
import argparse
import os
import subprocess
import sys


def run(cmd: list[str], cwd: str = None, check: bool = True):
    print(f"  > {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip(), file=sys.stderr)
    if check and result.returncode != 0:
        print(f"\nCommand failed with exit code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    return result


def main():
    parser = argparse.ArgumentParser(description="Deploy to Hugging Face Spaces")
    parser.add_argument("--username", required=True, help="Your HF username")
    parser.add_argument("--token", required=True, help="Your HF write token")
    parser.add_argument("--space-name", default="email-triage-env", help="Space repo name")
    args = parser.parse_args()

    repo_id = f"{args.username}/{args.space_name}"
    repo_url = f"https://huggingface.co/spaces/{repo_id}"
    git_url = f"https://user:{args.token}@huggingface.co/spaces/{repo_id}"

    print(f"\nDeploying to: {repo_url}")
    print("=" * 60)

    # 1. Install huggingface_hub if needed
    print("\n[1/5] Checking huggingface_hub...")
    try:
        import huggingface_hub
        print(f"  huggingface_hub {huggingface_hub.__version__} found.")
    except ImportError:
        print("  Installing huggingface_hub...")
        run([sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"])

    from huggingface_hub import HfApi

    api = HfApi(token=args.token)

    # 2. Create the Space (idempotent)
    print(f"\n[2/5] Creating Space '{repo_id}' (if not exists)...")
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="gradio",
            exist_ok=True,
            private=False,
        )
        print(f"  Space ready: {repo_url}")
    except Exception as e:
        print(f"  Error creating space: {e}", file=sys.stderr)
        sys.exit(1)

    # 3. Init git repo in AI_MODEL dir
    script_dir = os.path.dirname(os.path.abspath(__file__))
    print(f"\n[3/5] Initialising git repo in {script_dir}...")

    if not os.path.exists(os.path.join(script_dir, ".git")):
        run(["git", "init"], cwd=script_dir)
        run(["git", "checkout", "-b", "main"], cwd=script_dir)
    else:
        print("  Git repo already initialised.")

    # Configure git identity (required for commit)
    run(["git", "config", "user.email", "deploy@emailtriageenv.ai"], cwd=script_dir)
    run(["git", "config", "user.name", "EmailTriageEnv Deploy"], cwd=script_dir)

    # 4. Commit all files
    print("\n[4/5] Committing files...")
    run(["git", "add", "."], cwd=script_dir)
    result = run(
        ["git", "commit", "-m", "Deploy EmailTriageEnv to HF Spaces"],
        cwd=script_dir,
        check=False,
    )
    if result.returncode != 0 and "nothing to commit" in (result.stdout + result.stderr):
        print("  Nothing new to commit.")
    elif result.returncode != 0:
        print("  Commit failed.", file=sys.stderr)
        sys.exit(1)

    # 5. Push to HF Spaces
    print(f"\n[5/5] Pushing to {repo_url}...")

    # Set or update remote
    remotes = run(["git", "remote"], cwd=script_dir, check=False).stdout.strip()
    if "hf_space" in remotes:
        run(["git", "remote", "set-url", "hf_space", git_url], cwd=script_dir)
    else:
        run(["git", "remote", "add", "hf_space", git_url], cwd=script_dir)

    run(["git", "push", "hf_space", "main", "--force"], cwd=script_dir)

    print("\n" + "=" * 60)
    print(f"Deployed successfully!")
    print(f"Space URL : {repo_url}")
    print(f"Direct URL: https://{args.username}-{args.space_name}.hf.space")
    print("=" * 60)
    print("\nNote: The Space may take 1-2 minutes to build and start.")


if __name__ == "__main__":
    main()
