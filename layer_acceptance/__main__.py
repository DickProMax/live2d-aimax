from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import evaluate_bundle


def _error_report(message: str) -> dict[str, object]:
    return {
        "pass": False,
        "job_id": None,
        "session_id": None,
        "observed_gpu": None,
        "max_error": None,
        "errors": [message],
        "max_measured_error": None,
        "max_measured_rgb_error": None,
        "max_measured_alpha_error": None,
        "masked_pixel_count": None,
        "mismatch_pixel_count": None,
        "mismatch_bbox": None,
        "participating_layer_ids": [],
    }


class _JsonErrorArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits a structured JSON failure without tracebacks."""

    def error(self, message: str) -> None:
        sys.stdout.write(json.dumps(_error_report(f"CLI argument error: {message}"), indent=2) + "\n")
        raise SystemExit(2)


def _build_parser() -> argparse.ArgumentParser:
    parser = _JsonErrorArgumentParser(
        prog="layer_acceptance",
        description="Standalone QA verification CLI for synthetic RGBA layer bundles.",
    )
    parser.add_argument(
        "--plan",
        required=True,
        help="Path to plan JSON file (job_id, layer_ids, max_error).",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to RGBA reference PNG image.",
    )
    parser.add_argument(
        "--mask",
        required=True,
        help="Path to non-empty binary visible mask PNG image.",
    )
    parser.add_argument(
        "--bundle",
        required=True,
        help="Path to layer bundle directory containing manifest.json and layer PNGs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    try:
        report = evaluate_bundle(
            plan_path=args.plan,
            source_path=args.source,
            mask_path=args.mask,
            bundle_dir=args.bundle,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        report = _error_report(f"Unexpected error: {exc}")

    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report.get("pass") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
