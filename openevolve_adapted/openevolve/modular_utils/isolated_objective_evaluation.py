"""Run the existing CPU mathematical verifier in a separate trusted phase.

The candidate and scorer use one Slurm step. Candidate JSON and expensive
convolution/correlation stay inside resource limits; the parent applies the
unchanged reward mapping to the trusted objective and records existing evidence.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
from pathlib import Path
import yaml

from openevolve.modular_utils.evaluation_controller import UniversalEvaluationController
from openevolve.modular_utils.file_io_controller import DEFAULT_MAX_RESULT_BYTES, open_candidate_result
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal
from openevolve.modular_utils.trusted_temporary_directory import TrustedTemporaryDirectory


# The record contains only a verdict, a float, and at most 2000 error characters.
# ASCII JSON can encode one astral character as twelve bytes. Candidate data has
# its own existing max_result_bytes bound and is transferred without re-encoding.
TRUSTED_OBJECTIVE_RECORD_MAX_BYTES = 32768


def _verifier_source(evaluator) -> str:
    path = inspect.getsourcefile(evaluator.compute_objective_func)
    if not path or path != inspect.getsourcefile(evaluator.validate_solution_func):
        raise ValueError("isolated objective evaluation requires one trusted verifier module")
    source = Path(path).read_text(encoding="utf-8")
    pieces = []
    for node in ast.parse(source).body:
        # Configuration is injected by the trusted parent; avoid importing the
        # surrounding evaluator/runtime or executing a verifier's CLI entrypoint.
        if isinstance(node, ast.ImportFrom) and (
            node.module == "__future__" or (node.module or "").startswith("openevolve.")
        ):
            continue
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "openevolve_adapted.examples.ac_inequalities"
            and [alias.name for alias in node.names] == ["reference"]
        ):
            # The active shared AC verifier delegates to its frozen reference;
            # copy that trusted module too, preserving its function bodies.
            reference = evaluator.compute_objective_func.__globals__["reference"]
            reference_source = Path(inspect.getsourcefile(reference)).read_text(encoding="utf-8")
            pieces.append(
                "import types as _trusted_types\n"
                "reference = _trusted_types.ModuleType('trusted_ac_reference')\n"
                f"exec(compile({reference_source!r}, 'trusted_ac_reference.py', 'exec'), reference.__dict__)"
            )
            continue
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            continue
        pieces.append(ast.get_source_segment(source, node))
    return "\n\n".join(pieces)


def build_trusted_objective_program(evaluator, config, candidate_directory: str, max_bytes: int) -> str:
    problem_type = str(config["problem_type"])
    sanitized = problem_type.lower().replace("(", "").replace(")", "").replace(",", "_").replace(" ", "_")
    injected_config = {
        "problem_type": problem_type,
        "core_parameters": config.get("core_parameters", {}),
        "time_limit": config.get("time_limit"),
        "known_bound": config.get("known_bound"),
    }
    return f'''# Trusted mathematical verification; no model source is imported.
import json
import os
import stat
from contextlib import contextmanager

def get_current_problem_config():
    return json.loads({json.dumps(injected_config)!r})

{_verifier_source(evaluator)}

{inspect.getsource(open_candidate_result)}

_full_data = {{}}
_record = {{"valid": False, "has_solution_data": False, "error": "No solution found in program output"}}
try:
    with open_candidate_result({candidate_directory!r}, {sanitized + '_search_data/search_info.json'!r}, max_bytes={max_bytes}) as _stream:
        _payload = _stream.read({max_bytes} + 1)
    if len(_payload) > {max_bytes}:
        raise ValueError("candidate result exceeds its byte limit")
    _full_data = json.loads(_payload)
    if not isinstance(_full_data, dict):
        raise ValueError("candidate search_info must be an object")
    _current = _full_data.get("current_solution")
    if not isinstance(_current, dict) or not _current.get("data"):
        raise ValueError("No current solution data found")
except (ValueError, OSError, TypeError, RecursionError, OverflowError) as _exc:
    _full_data = {{}}
    _record["error"] = str(_exc)[:2000]
else:
    # This is the exact bounded payload parsed above, not a second read of the
    # candidate path. Numeric spelling, Unicode escapes, and all metadata survive.
    with open("trusted_solution.json", "xb") as _snapshot:
        _snapshot.write(_payload)
    _record["has_solution_data"] = True
    try:
        _valid, _error = validate_solution(_current["data"])
        if not _valid:
            raise ValueError("Validation failed: " + str(_error))
        _objective = compute_objective_value(_current["data"])
        _record.update(valid=True, objective_value=float(_objective))
    except ValueError as _exc:
        _record["error"] = str(_exc)[:2000]
with open("trusted_objective.json", "x", encoding="utf-8") as _output:
    json.dump(_record, _output, ensure_ascii=True, separators=(",", ":"))
'''


class IsolatedObjectiveEvaluationController(UniversalEvaluationController):
    def _run_program(self, program_path: str, temp_dir: str):
        try:
            return self._run_trusted_program(program_path, temp_dir)
        except OSError as exc:
            # These are parent-side staging/cleanup operations; candidate I/O
            # failures arrive as ExecutionResults from the isolated backend.
            raise ResourceContainmentFatal(
                "trusted_objective_io_failed", "Trusted mathematical filesystem operation failed: " + str(exc),
                diagnostics={**getattr(exc, "diagnostics", {}), "errno": exc.errno,
                             "filename": str(exc.filename) if exc.filename is not None else None},
            ) from exc

    def _run_trusted_program(self, program_path: str, temp_dir: str):
        self._trusted_record = {}
        self._trusted_full_data = {}
        settings = self.config["execution_backend"]["slurm_bwrap"]
        maximum = settings.get("max_result_bytes", DEFAULT_MAX_RESULT_BYTES)
        try:
            score_timeout = float(self.config["evaluator_timeout"]) - float(self.config["time_limit"])
            if not math.isfinite(score_timeout) or score_timeout <= 0:
                raise ValueError("no positive trusted-score margin")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ResourceContainmentFatal(
                "trusted_score_budget_unconfigured",
                "Isolated mathematical scoring requires evaluator.timeout above the candidate execution timeout",
            ) from exc
        with TrustedTemporaryDirectory(prefix="openevolve_trusted_score_") as score_directory:
            # Legacy task wrappers use save_search_results(), whose config
            # reader needs the original scientific variables. Mount only this
            # explicit data input; never expose the trainer's full YAML (keys,
            # backend controls, model setup, or checkpoint paths).
            scientific_input = Path(score_directory) / "task-input.yaml"
            scientific_input.write_text(yaml.safe_dump({
                "variables": copy.deepcopy(self.config["variables"]),
                "evaluator": {"timeout": self.config["evaluator_timeout"]},
            }, sort_keys=False), encoding="utf-8")
            candidate_environment = dict(settings.get("env_vars", {}))
            candidate_environment["OPENEVOLVE_CONFIG_PATH"] = str(scientific_input)
            score_program = Path(score_directory) / "score.py"
            score_program.write_text(
                build_trusted_objective_program(
                    self.base_problem_evaluator, self.config, str(Path(temp_dir).absolute()), maximum,
                ), encoding="utf-8",
            )
            result = self.execution_backend.run_pipeline([
                {
                    "name": "candidate", "program_path": str(Path(program_path).absolute()),
                    "working_directory": str(Path(temp_dir).absolute()),
                    "readonly_paths": [*settings.get("readonly_paths", []), str(scientific_input)],
                    "env_vars": candidate_environment,
                },
                {
                    "name": "score", "program_path": str(score_program),
                    "working_directory": score_directory,
                    "readonly_paths": [str(Path(temp_dir).absolute())],
                    "env_vars": dict(settings.get("env_vars", {})),
                    # Existing YAML evaluator outer-timeout margin;
                    # this does not reduce the candidate's execution deadline.
                    "timeout_seconds": score_timeout,
                },
            ], timeout_seconds=self.config["time_limit"])
            if result.success and not result.timeout_occurred and result.exit_code == 0:
                try:
                    with open_candidate_result(score_directory, "trusted_objective.json", max_bytes=TRUSTED_OBJECTIVE_RECORD_MAX_BYTES) as stream:
                        payload = stream.read(TRUSTED_OBJECTIVE_RECORD_MAX_BYTES + 1)
                    if len(payload) > TRUSTED_OBJECTIVE_RECORD_MAX_BYTES:
                        raise ValueError("trusted objective result exceeds its byte limit")
                    self._trusted_record = json.loads(payload)
                    if (
                        not isinstance(self._trusted_record, dict)
                        or type(self._trusted_record.get("valid")) is not bool
                        or type(self._trusted_record.get("has_solution_data")) is not bool
                        or (self._trusted_record["valid"] and not self._trusted_record["has_solution_data"])
                    ):
                        raise ValueError("trusted objective result has invalid schema")
                    if self._trusted_record["has_solution_data"]:
                        with open_candidate_result(score_directory, "trusted_solution.json", max_bytes=maximum) as stream:
                            payload = stream.read(maximum + 1)
                        if len(payload) > maximum:
                            raise ValueError("trusted solution snapshot exceeds its byte limit")
                        self._trusted_full_data = json.loads(payload)
                        if not isinstance(self._trusted_full_data, dict):
                            raise ValueError("trusted solution snapshot has invalid schema")
                except (OSError, ValueError, TypeError, RecursionError) as exc:
                    raise ResourceContainmentFatal(
                        "trusted_objective_result_invalid", f"Trusted mathematical scorer result is unavailable: {exc}",
                    ) from exc
            elif (
                (result.resource_telemetry or {}).get("failed_phase") == "score"
                and not self._is_closed_scoring_resource_failure(result)
            ):
                raise ResourceContainmentFatal(
                    "trusted_objective_phase_failed",
                    "Trusted mathematical scoring failed: " + result.stderr[-2000:],
                    diagnostics=result.resource_telemetry,
                )
            return result

    def _extract_solution_data(self, temp_dir: str):
        return self._trusted_full_data

    def _compute_objective_score(self, full_data):
        if not self._trusted_record["valid"]:
            raise ValueError(self._trusted_record.get("error", "Mathematical validation failed"))
        return self.base_problem_evaluator.score_validated_objective(
            full_data["current_solution"]["data"], self._trusted_record["objective_value"],
        )
