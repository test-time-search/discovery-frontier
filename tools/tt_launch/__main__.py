"""CLI for canonical resolved TT launches."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .core import (
    LaunchError,
    build_launch_artifacts,
    execute_payload,
    resolve_to_disk,
    resolve_resume_to_disk,
    submit_payload,
)
from slime.utils.tt_checkpoint import CheckpointError, load_checkpoint_manifest, select_checkpoint


def _handoff_launch(args, argv):
    # One deployment pointer also covers CLI calls from the retained checkout.
    current = Path(__file__).resolve().parents[2]
    pointer = subprocess.run(["git", "-C", str(current), "config", "--local", "--get", "tt.runtimeCheckout"],
                             capture_output=True, text=True, check=False)
    if pointer.returncode not in (0, 1):
        raise LaunchError("cannot read tt.runtimeCheckout deployment pointer")
    origin = None
    if args.command == "resume":
        path = (args.run_dir / "resume/checkpoints" / f"rollout_{args.checkpoint:07d}" / "manifest.json"
                if args.checkpoint is not None else select_checkpoint(args.run_dir))
        origin = load_checkpoint_manifest(path, verify_files=False)["origin_payload"]["repo_root_realpath"]
    # Existing experiments retain their checkpoint's source checkout.
    selected = origin or pointer.stdout.strip() or str(current)
    if not Path(selected).is_absolute():
        raise LaunchError("runtime checkout must be an absolute path")
    target = Path(selected).resolve()
    if target == current:
        return
    if not (target / "tools/tt_launch/__main__.py").is_file():
        raise LaunchError(f"checkpoint source checkout is unavailable: {target}")
    argv = list(argv)
    for index, token in enumerate(argv):
        flag = token.split("=", 1)[0]
        if flag in {"--config", "--method", "--run-dir"}:
            value = Path(token.split("=", 1)[1] if "=" in token else argv[index + 1])
            if flag == "--run-dir":
                value = value.resolve()
            elif value.is_relative_to(current):
                value = target / value.relative_to(current)
            if "=" in token:
                argv[index] = flag + "=" + str(value)
            else:
                argv[index + 1] = str(value)
    env = dict(os.environ, PYTHONPATH=f"{target}:{target / 'openevolve_adapted'}", PYTHONNOUSERSITE="1")
    os.chdir(target)
    os.execve(sys.executable, [sys.executable, "-m", "tools.tt_launch", *argv], env)


def _sets(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise LaunchError(f"--set requires KEY=VALUE; got {item!r}")
        key, value = item.split("=", 1)
        if not key or key in result:
            raise LaunchError(f"invalid or repeated --set key: {key!r}")
        result[key] = value
    return result


def _add_resolve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--purpose", choices=("smoke", "full"), required=True)
    parser.add_argument("--replicate", required=True)
    parser.add_argument(
        "--gpu-phased-verifier",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "In auto mode, smoke and full runs use phased verification for "
            "registered Qwen3-8B and Qwen3.8-27B gpu_mode profiles."
        ),
    )
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--launch-run-id")
    parser.add_argument("--save-interval", type=int,
                        help="Checkpoint cadence in completed rollouts; overrides SAVE_INTERVAL. "
                             "Use --set SAVE_INTERVAL=none to disable all periodic/final saving.")
    parser.add_argument("--checkpoint-stop-after", type=int,
                        help="Pause after this many completed rollouts at a checkpoint, preserving the original horizon.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tools.tt_launch")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_resolve_args(subparsers.add_parser("dry-run"))
    _add_resolve_args(subparsers.add_parser("resolve"))
    execute_parser = subparsers.add_parser("execute")
    execute_parser.add_argument("--payload", type=Path, required=True)
    submit_parser = subparsers.add_parser("submit", help="Submit a frozen heterogeneous CPU pool allocation")
    submit_parser.add_argument("--payload", type=Path, required=True)
    submit_parser.add_argument("--dry-run", action="store_true", help="Print exact sbatch argv without submitting")
    submit_parser.add_argument("--qos", help="Slurm QoS for both components (scheduling only)")
    submit_parser.add_argument("--partition", help="Slurm partition for the primary GPU node")
    submit_parser.add_argument("--cpu-partition", help="Slurm partition for the additional CPU nodes")
    submit_parser.add_argument("--account", help="Slurm account for both components; defaults to Slurm's user default")
    submit_parser.add_argument("--hold", action="store_true", help="Submit held for explicit review before release")
    resume_parser = subparsers.add_parser("resume")
    resume_parser.add_argument("--run-dir", type=Path, required=True)
    resume_parser.add_argument("--checkpoint", type=int,
                               help="Zero-based rollout ID; defaults to latest committed checkpoint.")
    resume_parser.add_argument("--num-rollout", type=int, help="Total training horizon, including the committed prefix")
    resume_parser.add_argument("--save-interval", type=int)
    resume_parser.add_argument("--checkpoint-stop-after", type=int)
    resume_parser.add_argument("--cpu-pool-config", type=Path,
                               help="Explicitly replace only the CPU pool with an approved repository-relative profile")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command in {"resolve", "dry-run", "resume"}:
            _handoff_launch(args, sys.argv[1:] if argv is None else argv)
        if args.command in {"dry-run", "resolve"}:
            overrides = _sets(args.overrides)
            if args.save_interval is not None:
                if "SAVE_INTERVAL" in overrides:
                    raise LaunchError("SAVE_INTERVAL was specified twice")
                overrides["SAVE_INTERVAL"] = str(args.save_interval)
            kwargs = {
                "config": args.config,
                "method": args.method,
                "purpose": args.purpose,
                "run_label": args.replicate,
                "gpu_phased_verifier": args.gpu_phased_verifier,
                "overrides": overrides,
                "launch_run_id": args.launch_run_id,
                "checkpoint_stop_after": args.checkpoint_stop_after,
            }
            if args.command == "dry-run":
                spec, payload = build_launch_artifacts(**kwargs)
                print(json.dumps({"spec": spec, "payload": payload}, indent=2, sort_keys=True))
            else:
                print(resolve_to_disk(**kwargs))
            return 0
        if args.command == "execute":
            return execute_payload(args.payload)
        if args.command == "submit":
            print(json.dumps(submit_payload(args.payload, dry_run=args.dry_run, qos=args.qos,
                                            partition=args.partition, cpu_partition=args.cpu_partition,
                                            **({"account": args.account} if args.account is not None else {}),
                                            **({"hold": True} if args.hold else {})), indent=2, sort_keys=True))
            return 0
        if args.command == "resume":
            print(resolve_resume_to_disk(run_dir=args.run_dir, checkpoint=args.checkpoint,
                                         checkpoint_stop_after=args.checkpoint_stop_after,
                                         **({"num_rollout": args.num_rollout} if args.num_rollout is not None else {}),
                                         **({"save_interval": args.save_interval} if args.save_interval is not None else {}),
                                         **({"cpu_pool_config": args.cpu_pool_config}
                                            if args.cpu_pool_config is not None else {})))
            return 0
        raise AssertionError(args.command)
    except (LaunchError, CheckpointError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
