"""Complete rollout checkpoints shared by the launcher and training driver.

Megatron owns model serialization.  This module publishes complete search/evidence
snapshots, paired with a finished model save when training is enabled.
It deliberately has no Torch, Ray, or evaluator imports.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Mapping


CHECKPOINT_SCHEMA = "tt_checkpoint_v1"
logger = logging.getLogger(__name__)


class CheckpointError(ValueError):
    pass


def resume_lambda_period(manifest: Mapping[str, Any], target: int) -> int | None:
    """Return the original schedule length across subsequent checkpoint resumes."""
    horizon = manifest["total_rollouts"]
    previous = (manifest.get("origin_payload", {}).get("resume") or {}).get("lambda_period")
    if target == horizon:
        return previous
    if type(target) is not int or target <= horizon or manifest["rollout_id"] + 1 != horizon:
        raise CheckpointError("a larger rollout horizon requires a completed source checkpoint")
    return previous or horizon


def json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, ensure_ascii=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"cannot read checkpoint record {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"checkpoint record must be an object: {path}")
    return value


def member_path(root: Path, relative: str) -> Path:
    value = Path(relative)
    if value.is_absolute() or not value.parts or ".." in value.parts:
        raise CheckpointError(f"invalid checkpoint member path: {relative!r}")
    path = root / value
    if not path.resolve().is_relative_to(root.resolve()):
        raise CheckpointError(f"checkpoint member escapes run directory: {relative}")
    return path


def _file_record(root: Path, path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CheckpointError(f"checkpoint member is not a regular file: {path}")
    return {"path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size, "sha256": file_digest(path)}


def _tree_records(root: Path, relative: str) -> list[dict[str, Any]]:
    path = member_path(root, relative)
    if path.is_file():
        return [_file_record(root, path)]
    if not path.is_dir() or path.is_symlink():
        raise CheckpointError(f"checkpoint member missing: {path}")
    files = sorted(item for item in path.rglob("*") if item.is_file() or item.is_symlink())
    if not files:
        raise CheckpointError(f"checkpoint directory is empty: {path}")
    return [_file_record(root, item) for item in files]


def load_checkpoint_manifest(path: str | Path, verify_files: bool = True) -> dict[str, Any]:
    manifest_path = Path(path).resolve()
    value = _read(manifest_path)
    digest = value.get("manifest_sha256")
    if value.get("schema_version") != CHECKPOINT_SCHEMA or value.get("status") != "complete":
        raise CheckpointError(f"not a committed TT checkpoint: {manifest_path}")
    if digest != json_digest({key: item for key, item in value.items() if key != "manifest_sha256"}):
        raise CheckpointError(f"checkpoint manifest hash mismatch: {manifest_path}")
    root = Path(value.get("run_dir", ""))
    if not root.is_absolute() or root.name != value.get("run_name"):
        raise CheckpointError("checkpoint run identity is invalid")
    rollout_id = value.get("rollout_id")
    horizon = value.get("total_rollouts")
    if type(rollout_id) is not int or type(horizon) is not int or not 0 <= rollout_id < horizon:
        raise CheckpointError("checkpoint rollout/horizon is invalid")
    expected = root / "resume" / "checkpoints" / f"rollout_{rollout_id:07d}" / "manifest.json"
    if manifest_path != expected.resolve():
        raise CheckpointError("checkpoint manifest is not at its bound run location")
    training = value.get("origin_payload", {}).get("base_job_env", {}).get("IS_TRAINING", "True")
    if training not in {"True", "False"}:
        raise CheckpointError("checkpoint training mode is invalid")
    if training == "False":
        if value.get("model_path") is not None or value.get("model_load_path") is not None:
            raise CheckpointError("search-only checkpoint must not contain a model checkpoint")
    elif value.get("model_path") != f"iter_{rollout_id:07d}":
        raise CheckpointError("checkpoint model iteration does not match rollout")
    paths = value.get("search_paths")
    if not isinstance(paths, dict) or set(paths) != {"database", "sampler", "datasource", "evidence"}:
        raise CheckpointError("checkpoint does not contain all search-state components")
    expected_search = {
        "database": f"rollout/evolving_gym_database_{rollout_id}",
        "sampler": f"rollout/tt_state_sampler_{rollout_id}.json",
        "datasource": f"rollout/global_dataset_state_dict_{rollout_id}.pt",
        "evidence": f"rollout/tt_evidence_state_{rollout_id}.json",
    }
    if paths != expected_search:
        raise CheckpointError("checkpoint search components do not match its rollout")
    if training == "True":
        model_load = member_path(root, value["model_load_path"])
        if model_load != expected.parent / "load":
            raise CheckpointError("checkpoint model load directory is not bound to the manifest")
        try:
            tracker = (model_load / "latest_checkpointed_iteration.txt").read_text().strip()
        except OSError as exc:
            raise CheckpointError("checkpoint-specific model tracker is missing") from exc
        if tracker != str(rollout_id):
            raise CheckpointError("checkpoint-specific model tracker is inconsistent")
        model_link = model_load / value["model_path"]
        if not model_link.is_symlink() or model_link.resolve() != (root / value["model_path"]).resolve():
            raise CheckpointError("checkpoint model load link is inconsistent")
    files = value.get("files")
    if not isinstance(files, list) or not files:
        raise CheckpointError("checkpoint has no file inventory")
    seen = set()
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise CheckpointError("checkpoint file inventory is malformed")
        target = member_path(root, item["path"])
        if item["path"] in seen or type(item.get("size_bytes")) is not int or item["size_bytes"] < 0:
            raise CheckpointError("checkpoint file inventory contains duplicate/invalid entries")
        if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
            raise CheckpointError("checkpoint file checksum is invalid")
        seen.add(item["path"])
        if verify_files:
            if target.is_symlink() or not target.is_file() or target.stat().st_size != item["size_bytes"]:
                raise CheckpointError(f"checkpoint member missing or size changed: {target}")
            if file_digest(target) != item["sha256"]:
                raise CheckpointError(f"checkpoint member checksum mismatch: {target}")
    components = {"model": value["model_path"], **paths} if training == "True" else paths
    for key, relative in components.items():
        indexed = {name for name in seen if name == relative or name.startswith(relative.rstrip("/") + "/")}
        if not indexed:
            raise CheckpointError(f"checkpoint inventory does not cover {key}")
        if verify_files:
            component = member_path(root, relative)
            actual = ({relative} if component.is_file() else {
                item.relative_to(root).as_posix()
                for item in component.rglob("*") if item.is_file() or item.is_symlink()
            })
            if actual != indexed:
                raise CheckpointError(f"checkpoint {key} contains unlisted or missing files")
    return value


def select_checkpoint(run_dir: str | Path, rollout_id: int | None = None) -> Path:
    root = Path(run_dir).resolve()
    if rollout_id is not None:
        path = root / "resume/checkpoints" / f"rollout_{rollout_id:07d}" / "manifest.json"
    else:
        choices = []
        for candidate in (root / "resume/checkpoints").glob("rollout_*/manifest.json"):
            match = re.fullmatch(r"rollout_(\d{7})", candidate.parent.name)
            if match:
                choices.append((int(match[1]), candidate))
        if not choices:
            raise CheckpointError(f"no complete TT checkpoint in {root}")
        path = max(choices)[1]
    # Corrupt published checkpoints are errors. Unpublished saves have no marker.
    load_checkpoint_manifest(path, verify_files=True)
    return path


def _runtime_sources(payload: Mapping[str, Any]) -> list[dict[str, str]]:
    env = payload["base_job_env"]
    records = []
    for key in ("INITIAL_PROGRAM", "EVALUATOR_FILE", "CONFIG_YAML", "MODEL_SCRIPT_PATH"):
        source = Path(env[key]).resolve()
        if not source.is_file():
            raise CheckpointError(f"runtime source missing: {source}")
        records.append({"key": key, "path": str(source), "sha256": file_digest(source)})
    return records


def publish_checkpoint(args: Any, rollout_id: int, search_paths: Mapping[str, str]) -> str:
    root = Path(args.save).resolve()
    payload_path = Path(os.environ["TT_LAUNCH_PAYLOAD_PATH"])
    payload = _read(payload_path)
    spec = _read(Path(payload["spec_path"]))
    training = not getattr(args, "debug_rollout_only", False)
    if payload["base_job_env"].get("IS_TRAINING", "True") != str(training):
        raise CheckpointError("checkpoint and launch training mode disagree")
    if payload["run_identity"]["run_name"] != root.name or payload["paths"]["run_dir"] != str(root):
        raise CheckpointError("training checkpoint and launch run directory disagree")
    if int(payload["invariants"]["num_rollout"]) != int(args.num_rollout):
        raise CheckpointError("training checkpoint and launch horizon disagree")
    if set(search_paths) != {"database", "sampler", "datasource", "evidence"}:
        raise CheckpointError("datasource save did not return all checkpoint components")
    model_path = f"iter_{rollout_id:07d}" if training else None
    directory = root / "resume/checkpoints" / f"rollout_{rollout_id:07d}"
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        raise CheckpointError(f"refusing to overwrite a committed checkpoint: {manifest_path}")
    inventory = []
    if training:
        inventory.extend(_tree_records(root, model_path))
        actor_ranks = int(payload["base_job_env"]["ACTOR_NUM_NODES"]) * int(
            payload["base_job_env"]["ACTOR_NUM_GPUS_PER_NODE"]
        )
        expected_proofs = {
            f"{model_path}/tt_training_state_rank_{rank:05d}.json" for rank in range(actor_ranks)
        }
        if not expected_proofs.issubset({item["path"] for item in inventory}):
            raise CheckpointError("checkpoint is missing rank-local training state proofs")
        proofs = [_read(root / name) for name in sorted(expected_proofs)]
        if any(proof.get("rollout_id") != rollout_id or proof.get("world_size") != actor_ranks
               or proof.get("rank") != rank for rank, proof in enumerate(proofs)):
            raise CheckpointError("checkpoint training proof ranks/iteration disagree")
        if sum(proof.get("optimizer_parameter_numel", 0) for proof in proofs) <= 0 or not any(
            proof.get("optimizer_state_tensor_count", 0) > 0 for proof in proofs
        ):
            raise CheckpointError("checkpoint has no nonempty optimizer-state proof")
    for relative in search_paths.values():
        inventory.extend(_tree_records(root, relative))
    sidecar = _read(member_path(root, search_paths["evidence"]))
    if sidecar.get("rollout_id") != rollout_id:
        raise CheckpointError("evidence snapshot and training rollout disagree")
    inventory.extend(sidecar.get("prefix_files", []))
    by_path = {}
    for item in inventory:
        if item["path"] in by_path and by_path[item["path"]] != item:
            raise CheckpointError("checkpoint components disagree about an artifact")
        by_path[item["path"]] = item
    model_load = None
    if training:
        model_load = directory / "load"
        model_load.mkdir(parents=True, exist_ok=True)
        link = model_load / model_path
        if link.exists() or link.is_symlink():
            if not link.is_symlink() or link.resolve() != (root / model_path).resolve():
                raise CheckpointError("checkpoint load link already exists with another target")
        else:
            link.symlink_to(root / model_path, target_is_directory=True)
        tracker = model_load / "latest_checkpointed_iteration.txt"
        with tracker.open("w", encoding="ascii") as handle:
            handle.write(f"{rollout_id}\n")
            handle.flush()
            os.fsync(handle.fileno())
    value = {
        "schema_version": CHECKPOINT_SCHEMA, "status": "complete",
        "run_name": root.name, "run_dir": str(root), "rollout_id": rollout_id,
        "total_rollouts": int(args.num_rollout), "model_path": model_path,
        "model_load_path": model_load.relative_to(root).as_posix() if model_load else None,
        "search_paths": dict(search_paths), "files": sorted(by_path.values(), key=lambda item: item["path"]),
        "origin_payload": payload, "origin_spec": spec,
        "runtime_sources": _runtime_sources(payload),
        "saved_at_unix_s": time.time(), "launch_run_id": payload["launch_run_id"],
        "wandb_run_id": getattr(args, "wandb_run_id", None),
    }
    value["manifest_sha256"] = json_digest(value)
    atomic_json(manifest_path, value)
    print(f"[tt-checkpoint] committed rollout_id={rollout_id} completed_steps={rollout_id + 1} manifest={manifest_path}", flush=True)
    return str(manifest_path)


@contextlib.contextmanager
def exclusive_run(root: str | Path):
    """A job-lifetime lock outside the fresh-only output directory."""
    import fcntl

    run = Path(root).resolve()
    locks = run.parent / ".tt_run_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{run.name}.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CheckpointError(f"another job is writing to {run}") from exc
        # The runtime shell inherits this open file description. Explicit
        # LOCK_UN would also unlock its copy if the executor unwinds while a
        # descendant is still writing. Close only our descriptor on exit; the
        # kernel releases the lock after the final inherited copy is closed.
        yield handle.fileno()


def prepare_resume(manifest_path: str | Path, invocation_id: str, *,
                   runtime_source_paths: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Called only by the executor under its run lock, before any workers start."""
    value = load_checkpoint_manifest(manifest_path, verify_files=True)
    root = Path(value["run_dir"])
    rollout_id = value["rollout_id"]
    for source in value["runtime_sources"]:
        source_path = Path(source["path"] if runtime_source_paths is None else runtime_source_paths[source["key"]])
        if not source_path.is_file():
            raise CheckpointError(f"resume runtime source missing: {source_path}")
        current_sha256 = file_digest(source_path)
        if current_sha256 == source["sha256"]:
            continue
        if source["key"] in {"EVALUATOR_FILE", "MODEL_SCRIPT_PATH"}:
            # Frozen argv and checkpoint state own the resumed experiment.
            # Runtime code updates keep their original provenance in the manifest.
            logger.warning(
                "Resuming with updated runtime code %s: %s "
                "(checkpoint_sha256=%s, current_sha256=%s)",
                source["key"], source_path, source["sha256"], current_sha256,
            )
        else:
            raise CheckpointError(f"resume task/model input changed: {source['path']}")
    from slime.utils.tt_checkpoint_outputs import rollback_resume_outputs

    rollback_resume_outputs(str(root), rollout_id, invocation_id,
                            value["search_paths"]["evidence"])
    # Saved but abandoned suffix checkpoints and partial saves cannot be picked
    # as the next 'latest', nor overwritten by a restarted training writer.
    archive = root / "resume/abandoned" / invocation_id / "checkpoint_files"
    candidates = []
    for pattern, regex in (
        ("iter_*", r"iter_(\d+)"),
        ("rollout/evolving_gym_database_*", r"evolving_gym_database_(\d+)"),
        ("rollout/tt_state_sampler_*.json", r"tt_state_sampler_(\d+)\.json"),
        ("rollout/tt_evidence_state_*.json", r"tt_evidence_state_(\d+)\.json"),
        ("rollout/global_dataset_state_dict_*.pt", r"global_dataset_state_dict_(\d+)\.pt"),
    ):
        for candidate in root.glob(pattern):
            match = re.fullmatch(regex, candidate.name)
            if match and int(match[1]) > rollout_id:
                candidates.append(candidate)
    for candidate in candidates:
        destination = archive / candidate.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise CheckpointError(f"resume archive target already exists: {destination}")
        shutil.move(str(candidate), str(destination))
    return value
