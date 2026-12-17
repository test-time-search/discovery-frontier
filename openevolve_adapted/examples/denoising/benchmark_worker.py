from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openevolve_adapted.examples.denoising.postrun_benchmarks import _run_default_dataset_row


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Internal denoising benchmark worker.")
    parser.add_argument("--program-path", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--result-path", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--allow-missing-datasets", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result_path = Path(args.result_path)
    try:
        row = _run_default_dataset_row(
            Path(args.program_path),
            args.dataset,
            Path(args.data_root) if args.data_root else None,
            args.allow_missing_datasets,
        )
    except Exception as exc:
        row = {
            "dataset": args.dataset,
            "status": "error",
            "reason": "exception",
            "error": str(exc),
        }
    _atomic_write_json(result_path, row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
