"""Serve a local trained CNN and the compiled NeuroLoad dashboard."""

import argparse
from pathlib import Path

import uvicorn

from backend.app.main import create_app


def main() -> None:
    """Start the verified recorded-replay app on the loopback interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument(
        "--baseline-run", "--comparison-run", type=Path,
        help="Model comparison report on the CNN replay split",
    )
    parser.add_argument("--explain-run", type=Path, help="Run containing the saved logistic regression")
    parser.add_argument("--forest-run", type=Path, help="Run containing the computed Random Forest importance")
    parser.add_argument("--loso-run", type=Path, help="Run containing development LOSO results")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--frontend-dir", type=Path, default=Path("frontend/dist"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(
        create_app(
            args.data_dir, args.run, args.frontend_dir,
            baseline_directory=args.baseline_run, explanation_directory=args.explain_run,
            forest_directory=args.forest_run,
            loso_directory=args.loso_run,
        ),
        host="127.0.0.1", port=args.port,
    )


if __name__ == "__main__":
    main()
