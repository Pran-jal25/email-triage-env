"""
server/app.py — re-exports the main FastAPI app for OpenEnv multi-mode deployment.
The validator expects server/app.py to exist with an `app` object.
"""
from app import app  # noqa: F401

__all__ = ["app"]
