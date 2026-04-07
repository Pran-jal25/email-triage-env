"""
server/app.py — OpenEnv multi-mode deployment entry point.
Re-exports the main FastAPI app and provides a callable main() function.
"""
import os
from app import app  # noqa: F401

__all__ = ["app"]


def main():
    import uvicorn
    uvicorn.run(
        "app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 7860)),
        workers=int(os.environ.get("WORKERS", 1)),
    )


if __name__ == "__main__":
    main()
