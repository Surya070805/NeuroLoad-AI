"""Serve a local trained CNN and the compiled NeuroLoad dashboard."""

import argparse
import os
from pathlib import Path

import uvicorn

from backend.app.main import create_app


def main() -> None:
    """Start the verified recorded-replay app on the loopback interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=os.environ.get("RUN_DIR") or None, type=Path)
    parser.add_argument(
        "--baseline-run", "--comparison-run", type=Path,
        help="Model comparison report on the CNN replay split",
    )
    parser.add_argument("--explain-run", type=Path, help="Run containing the saved logistic regression")
    parser.add_argument("--forest-run", type=Path, help="Run containing the computed Random Forest importance")
    parser.add_argument("--loso-run", type=Path, help="Run containing development LOSO results")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--frontend-dir", type=Path, default=Path("frontend/dist"))
    parser.add_argument("--api-only", action="store_true")
    parser.add_argument("--uploads-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.run is None or not args.run.is_dir():
        parser.error("Set --run or RUN_DIR to an existing CNN run directory")
    uvicorn.run(
        create_app(
            args.data_dir, args.run, None if args.api_only else args.frontend_dir,
            baseline_directory=args.baseline_run, explanation_directory=args.explain_run,
            forest_directory=args.forest_run,
            loso_directory=args.loso_run,
            uploads_directory=args.uploads_dir,
        ),
        host=args.host, port=args.port,
    )


if __name__ == "__main__":
    main()
