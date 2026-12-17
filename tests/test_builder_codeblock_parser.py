from __future__ import annotations

import ast
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
OPENEVOLVE_ROOT = ROOT / "openevolve_adapted"
for path in (ROOT, OPENEVOLVE_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


from openevolve.database import Program
from openevolve.evolving_gym.single_task_gym import (
    SingleTaskEvolvingGym,
    _BUILDER_REF_TO_LANGUAGE,
    _last_codeblock_postprocess,
)
from openevolve.evolving_gym.tt_state import TTState
from openevolve.phased_verifier import PreparedExternalEvaluation, PreparedTerminalFailure
from openevolve.prompt.builder_context import PromptBuilderContext
from openevolve_adapted.examples.denoising import upstream_source as denoising_upstream_source
from openevolve_adapted.examples.denoising.prompt_builder import build_denoising_prompt


def _make_gym(*, builder_ref: str | None, problem_type: str, language: str):
    gym = SingleTaskEvolvingGym.__new__(SingleTaskEvolvingGym)
    gym.evolving_gym_mode = "tt_discover"
    gym._evaluation_semaphore = asyncio.Semaphore(1)
    gym.config = SimpleNamespace(
        prompt=SimpleNamespace(builder_ref=builder_ref),
        template_variables={"PROBLEM_TYPE": problem_type},
        diff_based_evolution=True,
        language=language,
        max_code_length=100_000,
        evaluator=SimpleNamespace(timeout=5),
    )
    gym.score_transform_config = None
    gym.database = SimpleNamespace(programs={})
    gym._tt_sampler = None
    gym.log_prompts = False
    return gym


class _FakeEvaluator:
    def __init__(self):
        self.seen_code = None

    async def evaluate_program(self, code, child_id):
        self.seen_code = code
        return {"raw_score": 1.0, "reward": 1.0, "validity": 1.0, "correctness": 1.0}

    def get_pending_artifacts(self, child_id):
        return {}


def _wrapped_candidate_source(wrapper):
    return next(
        node.args[0].value
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_tt_module_file"
        and node.func.attr == "write"
    )


class _FakeSampler:
    def __init__(self):
        self.initial_states: list[TTState] = []

    def is_empty(self):
        return True

    def add_initial_states(self, states, save=True):
        self.initial_states = list(states)

    def iter_states(self):
        return list(self.initial_states)


def _module(name: str, **attrs):
    mod = ModuleType(name)
    if name in {
        "scipy",
        "scipy.spatial",
        "sklearn",
        "scprep",
        "openproblems",
        "openproblems.data",
        "openproblems.tasks",
        "openproblems.tasks.denoising",
        "openproblems.tasks.denoising.datasets",
        "molecular_cross_validation",
    }:
        mod.__path__ = []
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _install_denoising_wrapper_stubs(monkeypatch):
    import numpy as np

    scipy = _module("scipy")
    scipy_sparse = _module(
        "scipy.sparse",
        csr_matrix=lambda x: x,
        issparse=lambda x: False,
    )
    scipy_linalg = _module("scipy.linalg")
    scipy_spatial = _module("scipy.spatial")
    scipy_distance = _module(
        "scipy.spatial.distance",
        cdist=lambda *args, **kwargs: None,
        pdist=lambda *args, **kwargs: None,
        squareform=lambda *args, **kwargs: None,
    )
    scipy.sparse = scipy_sparse
    scipy.linalg = scipy_linalg
    scipy.spatial = scipy_spatial
    scipy_spatial.distance = scipy_distance

    sklearn = _module("sklearn")
    sklearn_metrics = _module(
        "sklearn.metrics",
        mean_squared_error=lambda a, b: float(np.mean((np.asarray(a) - np.asarray(b)) ** 2)),
    )
    sklearn_neighbors = _module("sklearn.neighbors", NearestNeighbors=object)
    sklearn_decomposition = _module(
        "sklearn.decomposition",
        PCA=object,
        TruncatedSVD=object,
    )
    sklearn_cluster = _module("sklearn.cluster", KMeans=object)
    sklearn.metrics = sklearn_metrics

    scprep_utils = _module("scprep.utils", toarray=lambda x: np.asarray(x))
    scprep_normalize = _module(
        "scprep.normalize",
        library_size_normalize=lambda x, *args, **kwargs: np.asarray(x),
    )
    scprep = _module("scprep", utils=scprep_utils, normalize=scprep_normalize)

    class _AnnData:
        def __init__(self, X):
            self.X = np.asarray(X, dtype=float)

    scanpy_pp = _module(
        "scanpy.pp",
        normalize_total=lambda adata, target_sum=10000: None,
        log1p=lambda adata: setattr(adata, "X", np.log1p(adata.X)),
    )
    scanpy = _module("scanpy", pp=scanpy_pp)

    class _Adata:
        pass

    def _load_pancreas(test=False, keep_techs=None):
        adata = _Adata()
        adata.obsm = {}
        return adata

    def _split_data(adata, seed=42):
        adata.obsm["train"] = np.array([[1.0, 2.0], [3.0, 4.0]])
        adata.obsm["test"] = np.array([[1.0, 2.0], [3.0, 4.0]])
        return adata

    openproblems_data = _module("openproblems.data", no_cleanup=lambda: None)
    openproblems_pancreas = _module("openproblems.data.pancreas", load_pancreas=_load_pancreas)
    openproblems = _module("openproblems", data=openproblems_data)
    openproblems_tasks = _module("openproblems.tasks")
    openproblems_tasks_denoising = _module("openproblems.tasks.denoising")
    openproblems_tasks_datasets = _module("openproblems.tasks.denoising.datasets")
    openproblems_tasks_utils = _module(
        "openproblems.tasks.denoising.datasets.utils",
        split_data=_split_data,
    )
    molecular_cv = _module("molecular_cross_validation")
    molecular_cv_sweep = _module(
        "molecular_cross_validation.mcv_sweep",
        poisson_nll_loss=lambda *args, **kwargs: 0.05,
    )

    modules = {
        "scipy": scipy,
        "scipy.sparse": scipy_sparse,
        "scipy.linalg": scipy_linalg,
        "scipy.spatial": scipy_spatial,
        "scipy.spatial.distance": scipy_distance,
        "sklearn": sklearn,
        "sklearn.metrics": sklearn_metrics,
        "sklearn.neighbors": sklearn_neighbors,
        "sklearn.decomposition": sklearn_decomposition,
        "sklearn.cluster": sklearn_cluster,
        "graphtools": _module("graphtools"),
        "scprep": scprep,
        "scprep.utils": scprep_utils,
        "scprep.normalize": scprep_normalize,
        "anndata": _module("anndata", AnnData=_AnnData),
        "scanpy": scanpy,
        "scanpy.pp": scanpy_pp,
        "openproblems": openproblems,
        "openproblems.data": openproblems_data,
        "openproblems.data.pancreas": openproblems_pancreas,
        "openproblems.tasks": openproblems_tasks,
        "openproblems.tasks.denoising": openproblems_tasks_denoising,
        "openproblems.tasks.denoising.datasets": openproblems_tasks_datasets,
        "openproblems.tasks.denoising.datasets.utils": openproblems_tasks_utils,
        "molecular_cross_validation": molecular_cv,
        "molecular_cross_validation.mcv_sweep": molecular_cv_sweep,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_last_codeblock_postprocess_takes_last_block_without_separators():
    response = """<think>scratch</think>
```python
def old():
    return 0
```
final:
```python
def new():
    return 1
```
"""

    assert _last_codeblock_postprocess(response, ["python"]) == "def new():\n    return 1"


def test_last_codeblock_postprocess_matches_tt_discover_strict_empty_behavior():
    assert _last_codeblock_postprocess("no fenced code here", ["cpp"]) == ""
    assert _last_codeblock_postprocess("```cpp\n\n```", ["cpp"]) == ""


def test_denoising_upstream_source_extraction_uses_ast_snapshot():
    magic_source = denoising_upstream_source.MAGIC_FUNC
    golden = (ROOT / "tests" / "fixtures" / "denoising" / "magic_denoise.golden.py").read_text()
    assert magic_source.rstrip() == golden.rstrip()

    upstream_text = (ROOT / "openevolve_adapted" / "examples" / "denoising" / "reference" / "utils.py").read_text()
    upstream_tree = ast.parse(upstream_text)
    upstream_magic = next(
        node for node in upstream_tree.body if isinstance(node, ast.FunctionDef) and node.name == "magic_denoise"
    )
    extracted_magic = ast.parse(magic_source).body[0]
    assert ast.dump(extracted_magic, include_attributes=False) == ast.dump(
        upstream_magic, include_attributes=False
    )

    for name in ("evaluate_mse", "evaluate_poisson", "run_denoising_eval"):
        assert f"def {name}" in denoising_upstream_source.extract_upstream_function_source(name)


def test_ac_builder_response_uses_python_codeblock_without_identical_failure():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    evaluator = _FakeEvaluator()
    gym.evaluator = evaluator
    parent = Program(id="parent", code="def propose_candidate():\n    return []\n", language="python")
    response = "```python\ndef propose_candidate():\n    return []\n```"

    result = asyncio.run(
        gym.response_scorer(response, parent, {"state_id": "s0", "construction": [1.0, 1.0]})
    )

    assert "AC TTT-discover evaluation wrapper" in evaluator.seen_code
    assert "def propose_candidate():\n    return []" in _wrapped_candidate_source(evaluator.seen_code)
    assert result.child_program.code == "def propose_candidate():\n    return []"
    assert result.child_program.metadata["tt_state_code"] == response
    assert result.child_metrics["validity"] == 1.0
    assert result.artifacts["tt_update_status"] == "skipped_no_context"


@pytest.mark.parametrize(
    ("task", "problem_type", "entrypoint"),
    [
        ("ac1", "first_autocorrelation_inequality", "propose_candidate"),
        ("ac2", "second_autocorrelation_inequality", "construct_function"),
    ],
)
@pytest.mark.parametrize("path", ["direct", "phased"])
@pytest.mark.parametrize(
    ("limit", "code_length", "accepted"),
    [(None, 50_001, True), (50_000, 50_000, True), (50_000, 50_001, False)],
)
def test_ac_source_character_limit_preserves_code(
    task, problem_type, entrypoint, path, limit, code_length, accepted,
):
    gym = _make_gym(
        builder_ref=f"openevolve_adapted.examples.ac_inequalities.prompt_builder:build_{task}_prompt",
        problem_type=problem_type,
        language="python",
    )
    gym.config.max_code_length = limit
    gym.evaluator = _FakeEvaluator()
    parent = Program(id="parent", code=f"def {entrypoint}():\n    return []", language="python")
    prefix = f"def {entrypoint}():\n    return [1.0]\n# "
    # Multibyte comments also distinguish the character limit from a byte limit.
    code = prefix + "界" * (code_length - len(prefix))
    response = f"```python\n{code}\n```"
    context = {"state_id": "s0", "construction": [1.0, 1.0]}

    if path == "phased":
        result = gym.prepare_response_for_external_verifier(response, parent, context)
        assert result.child_code == code
        assert gym.evaluator.seen_code is None
        if accepted:
            assert isinstance(result, PreparedExternalEvaluation)
            assert result.child_state_code == response
            evaluation_code = result.evaluation_code
        else:
            assert isinstance(result, PreparedTerminalFailure)
            assert result.error_type == "max_code_length"
            assert "50001 > 50000" in result.error_message
            return
    else:
        result = asyncio.run(gym.response_scorer(response, parent, context))
        assert result.child_program.code == code
        if accepted:
            assert result.child_metrics["validity"] == 1.0
            assert result.child_program.metadata["tt_state_code"] == response
            evaluation_code = gym.evaluator.seen_code
        else:
            assert result.child_metrics["validity"] == 0.0
            assert result.artifacts["error_type"] == "max_code_length"
            assert "50001 > 50000" in result.artifacts["error"]
            assert gym.evaluator.seen_code is None
            return

    assert _wrapped_candidate_source(evaluation_code).endswith(f"{code}\n")


def test_ac_builder_missing_tt_construction_fails_before_evaluation():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    evaluator = _FakeEvaluator()
    gym.evaluator = evaluator
    parent = Program(id="parent", code="def propose_candidate():\n    return []\n", language="python")
    response = "```python\ndef propose_candidate():\n    return [1.0]\n```"

    result = asyncio.run(gym.response_scorer(response, parent))

    assert evaluator.seen_code is None
    assert result.artifacts["error_type"] == "ac_evaluation_wrapper_setup_failed"
    assert result.child_program.code == "def propose_candidate():\n    return [1.0]"
    assert result.child_metrics["validity"] == 0.0


def test_ahc_builder_response_uses_cpp_codeblock():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt",
        problem_type="ahc039",
        language="cpp",
    )
    evaluator = _FakeEvaluator()
    gym.evaluator = evaluator
    parent = Program(id="parent", code="int main() { return 0; }\n", language="cpp")
    response = "<think>analysis</think>\n```cpp\nint main() { return 1; }\n```"

    result = asyncio.run(gym.response_scorer(response, parent))

    assert evaluator.seen_code == "int main() { return 1; }"
    assert result.child_program.code == "int main() { return 1; }"
    assert result.child_metrics["validity"] == 1.0


@pytest.mark.parametrize(
    ("builder_ref", "problem_type"),
    [
        (
            "openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt",
            "circle_packing_n26",
        ),
        (
            "openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt",
            "gpu_mode_trimul",
        ),
        (
            "openevolve_adapted.examples.gpu_mode.prompt_builder:build_mla_decode_prompt",
            "gpu_mode_mla_decode_nvidia",
        ),
    ],
)
def test_non_ac_python_builders_use_full_codeblock_parser(builder_ref, problem_type):
    gym = _make_gym(
        builder_ref=builder_ref,
        problem_type=problem_type,
        language="python",
    )
    gym.evaluator = _FakeEvaluator()
    parent = Program(id="parent", code="def solve():\n    return None\n", language="python")
    response = "```python\ndef solve():\n    return 1\n```"

    result = asyncio.run(gym.response_scorer(response, parent))

    evaluator = gym.evaluator
    expected_code = "def solve():\n    return 1"
    if problem_type == "circle_packing_n26":
        wrapper = ast.parse(evaluator.seen_code)
        embedded_code = next(
            node.value for node in wrapper.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_tt_child_code" for target in node.targets)
        )
        assert ast.literal_eval(embedded_code) == expected_code
    else:
        assert evaluator.seen_code == expected_code
    assert result.child_program.code == expected_code
    assert result.child_metrics["validity"] == 1.0


def test_denoising_builder_uses_full_codeblock_parser_and_evaluation_wrapper():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt",
        problem_type="denoising_pancreas",
        language="python",
    )
    evaluator = _FakeEvaluator()
    gym.evaluator = evaluator
    parent = Program(id="parent", code=denoising_upstream_source.MAGIC_FUNC, language="python")
    response = "```python\ndef magic_denoise(X, **kwargs):\n    return X\n```"

    result = asyncio.run(gym.response_scorer(response, parent, {"state_id": "s0"}))

    assert "Denoising isolated candidate wrapper" in evaluator.seen_code
    assert '"DENOISING_TRAIN_PATH"' in evaluator.seen_code
    assert '"denoised.npy"' in evaluator.seen_code
    assert '"post_train.npy"' in evaluator.seen_code
    assert "def run_denoising():" not in evaluator.seen_code
    assert result.child_program.code == "def magic_denoise(X, **kwargs):\n    return X"
    assert result.child_metrics["validity"] == 1.0


def test_ac1_evaluation_wrapper_executes_entrypoint_and_writes_search_info(tmp_path, monkeypatch):
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    wrapper = gym._build_ac_evaluation_code(
        "def propose_candidate():\n    return [1.0, 2.0, 3.0]\n",
        {"state_id": "s0", "construction": [0.5, 0.5]},
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
    exec(compile(wrapper, "wrapped_ac1.py", "exec"), {"__name__": "__main__"})

    info_path = tmp_path / "unknown_search_data" / "search_info.json"
    payload = json.loads(info_path.read_text())
    assert payload["current_solution"]["data"] == [1.0, 2.0, 3.0]


def test_ac2_evaluation_wrapper_executes_entrypoint_and_writes_search_info(tmp_path, monkeypatch):
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt",
        problem_type="second_autocorrelation_inequality",
        language="python",
    )
    wrapper = gym._build_ac_evaluation_code(
        "def construct_function():\n    return [0.1, 0.2, 0.3]\n",
        {"state_id": "s0", "construction": [0.5, 0.5]},
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
    exec(compile(wrapper, "wrapped_ac2.py", "exec"), {"__name__": "__main__"})

    info_path = tmp_path / "unknown_search_data" / "search_info.json"
    payload = json.loads(info_path.read_text())
    assert payload["current_solution"]["data"] == [0.1, 0.2, 0.3]


@pytest.mark.parametrize(
    "child_code,expected",
    [
        ("def propose_candidate():\n    return [1, 2, 3]\n", [1, 2, 3]),
        ("def propose_candidate():\n    return [-1.0, 0.5, 2000.0]\n", [-1.0, 0.5, 2000.0]),
        (
            "import numpy as np\n\ndef propose_candidate():\n    return [np.float64(0.25), 1.0]\n",
            [0.25, 1.0],
        ),
    ],
)
def test_ac_wrapper_accepts_upstream_compatible_sequence_elements(
    child_code,
    expected,
    tmp_path,
    monkeypatch,
):
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    wrapper = gym._build_ac_evaluation_code(child_code, {"state_id": "s0", "construction": [0.5, 0.5]})

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
    exec(compile(wrapper, "wrapped_ac_accept.py", "exec"), {"__name__": "__main__"})

    payload = json.loads((tmp_path / "unknown_search_data" / "search_info.json").read_text())
    assert payload["current_solution"]["data"] == expected


def test_ac_wrapper_preserves_model_helpers_and_starting_construction(tmp_path, monkeypatch):
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    child_code = """def evaluate_sequence(sequence):
    return 3.0

height_sequence_1 = [9.0]

def propose_candidate():
    return [height_sequence_1[0], evaluate_sequence([1.0])]
"""
    wrapper = gym._build_ac_evaluation_code(
        child_code,
        {"state_id": "s0", "construction": [2.0, 2.0]},
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
    exec(compile(wrapper, "wrapped_pre_inject.py", "exec"), {"__name__": "__main__"})

    info_path = tmp_path / "unknown_search_data" / "search_info.json"
    payload = json.loads(info_path.read_text())
    data = payload["current_solution"]["data"]
    assert data == [9.0, 3.0]


@pytest.mark.parametrize(
    "mode,problem_type,entrypoint",
    [
        ("ac1", "first_autocorrelation_inequality", "propose_candidate"),
        ("ac2", "second_autocorrelation_inequality", "construct_function"),
    ],
)
def test_ac_wrapper_imports_candidate_and_invokes_search_once(
    mode, problem_type, entrypoint, tmp_path, monkeypatch,
):
    gym = _make_gym(
        builder_ref=f"openevolve_adapted.examples.ac_inequalities.prompt_builder:build_{mode}_prompt",
        problem_type=problem_type,
        language="python",
    )
    child_code = f'''calls = 0

def {entrypoint}():
    global calls
    calls += 1
    assert __name__ == "program"
    return [calls, evaluate_sequence([1.0]), height_sequence_1[0]]

if __name__ == "__main__":
    {entrypoint}()
    raise RuntimeError("candidate main guard must not run")
'''
    wrapper = gym._build_ac_evaluation_code(child_code, {"construction": [0.5, 0.5]})
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
    exec(compile(wrapper, "wrapped_ac.py", "exec"), {"__name__": "__main__"})

    data = json.loads((tmp_path / "unknown_search_data/search_info.json").read_text())
    assert data["current_solution"]["data"][0] == 1
    assert data["current_solution"]["data"][2] == 0.5


def test_ac_wrapper_spawn_worker_preserves_model_helper_binding(
    tmp_path,
):
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    child_code = """import multiprocessing

def evaluate_sequence(_sequence):
    return 3.0

def spawned_worker(queue):
    queue.put(evaluate_sequence([1.0, 1.0]))

def propose_candidate():
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=spawned_worker, args=(queue,))
    process.start()
    value = queue.get(timeout=10)
    process.join(timeout=10)
    if process.exitcode != 0:
        raise RuntimeError(f"spawn worker failed: {process.exitcode}")
    return [value]
"""
    wrapper = gym._build_ac_evaluation_code(
        child_code,
        {"state_id": "s0", "construction": [2.0, 2.0]},
    )
    # The real evaluator also names its wrapper program.py. Its source must not
    # be overwritten by the importable candidate module used by spawn workers.
    wrapper_path = tmp_path / "program.py"
    wrapper_path.write_text(wrapper, encoding="utf-8")
    env = os.environ.copy()
    env.pop("OPENEVOLVE_CONFIG_PATH", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(OPENEVOLVE_ROOT), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    completed = subprocess.run(
        [sys.executable, str(wrapper_path)],
        cwd=str(tmp_path),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=20,
    )

    assert completed.returncode == 0, completed.stderr
    assert wrapper_path.read_text() == wrapper
    payload = json.loads(
        (tmp_path / "unknown_search_data" / "search_info.json").read_text()
    )
    assert payload["current_solution"]["data"] == [3.0]


def test_ac_wrapper_injects_evaluate_sequence_aliases():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    wrapper = gym._build_ac_evaluation_code(
        "def propose_candidate():\n    return [evaluate_sequence_1([1.0])]\n",
        {"state_id": "s0", "construction": [0.5, 0.5]},
    )

    assert "evaluate_sequence_1 = evaluate_sequence" in wrapper


@pytest.mark.parametrize(
    "child_code",
    [
        "def helper():\n    return [1.0]\n",
        "def propose_candidate():\n    return None\n",
        "def propose_candidate():\n    return object()\n",
        "def propose_candidate():\n    return []\n",
        "def propose_candidate():\n    return (1.0, 2.0)\n",
        "import numpy as np\n\ndef propose_candidate():\n    return np.array([1.0, 2.0])\n",
        "def propose_candidate():\n    return [True, 1.0]\n",
        "import numpy as np\n\ndef propose_candidate():\n    return [np.float32(1.0), 2.0]\n",
        "def propose_candidate():\n    return [float('nan')]\n",
        "def propose_candidate():\n    return [float('inf')]\n",
    ],
)
def test_ac_wrapper_bad_entrypoint_outputs_fail_clearly(child_code, tmp_path, monkeypatch):
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt",
        problem_type="first_autocorrelation_inequality",
        language="python",
    )
    wrapper = gym._build_ac_evaluation_code(
        child_code,
        {"state_id": "s0", "construction": [0.5, 0.5]},
    )

    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError):
        exec(compile(wrapper, "wrapped_bad.py", "exec"), {"__name__": "__main__"})


def test_denoising_evaluation_wrapper_exports_prediction_and_post_call_input(tmp_path, monkeypatch):
    import numpy as np

    _install_denoising_wrapper_stubs(monkeypatch)
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt",
        problem_type="denoising_pancreas",
        language="python",
    )
    wrapper = gym._build_denoising_evaluation_code(
        "def magic_denoise(X, **kwargs):\n    prediction = X + 1\n    X *= 2\n    return prediction\n"
    )
    assert "openevolve.modular_utils.file_io_controller" not in wrapper

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENEVOLVE_CONFIG_PATH", raising=False)
    original = np.array([[1.0, 2.0], [3.0, 4.0]])
    train_path = tmp_path / "train.npy"
    np.save(train_path, original)
    monkeypatch.setenv("DENOISING_TRAIN_PATH", str(train_path))
    exec(compile(wrapper, "wrapped_denoising.py", "exec"), {"__name__": "__main__"})

    np.testing.assert_array_equal(np.load(tmp_path / "denoised.npy", allow_pickle=False), original + 1)
    np.testing.assert_array_equal(np.load(tmp_path / "post_train.npy", allow_pickle=False), original * 2)
    np.testing.assert_array_equal(np.load(train_path, allow_pickle=False), original)
    layout = json.loads((tmp_path / "post_train_layout.json").read_text())
    assert layout["strides"] == list(original.strides)
    assert not (tmp_path / "denoising_pancreas_search_data" / "search_info.json").exists()


def test_denoising_evaluation_wrapper_missing_magic_fails_clearly(tmp_path, monkeypatch):
    import numpy as np

    _install_denoising_wrapper_stubs(monkeypatch)
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt",
        problem_type="denoising_pancreas",
        language="python",
    )
    wrapper = gym._build_denoising_evaluation_code("def helper():\n    return None\n")
    train_path = tmp_path / "train.npy"
    np.save(train_path, np.ones((2, 2)))
    monkeypatch.setenv("DENOISING_TRAIN_PATH", str(train_path))

    monkeypatch.chdir(tmp_path)
    with pytest.raises(AttributeError, match="magic_denoise"):
        exec(compile(wrapper, "wrapped_denoising_bad.py", "exec"), {"__name__": "__main__"})


def test_denoising_initial_state_uses_upstream_magic():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt",
        problem_type="denoising_pancreas",
        language="python",
    )
    gym._tt_sampler = _FakeSampler()
    gym.tt_batch_size = 1
    initial_program = Program(id="initial", code="legacy local code", language="python")
    gym.database.programs[initial_program.id] = initial_program

    assert gym._tt_initial_state_code_source() == "tt_discover_denoising_magic_v2"
    gym._initialize_tt_sampler_if_needed(initial_program, {}, {})

    state = gym._tt_sampler.initial_states[0]
    assert state.timestep == -1
    assert state.code == denoising_upstream_source.MAGIC_FUNC
    assert state.value == pytest.approx(0.24)
    assert state.raw_score == pytest.approx(0.2316)
    assert state.construction == []
    assert state.metadata == {
        "source": "tt_discover_denoising_magic_v2",
        "problem_type": "denoising_pancreas",
        "mse": 0.2316,
        "poisson": 0.0370,
    }


def test_denoising_initial_prompt_uses_upstream_magic_state():
    state = TTState(
        timestep=-1,
        value=0.24,
        raw_score=0.2316,
        code=denoising_upstream_source.MAGIC_FUNC,
        construction=[],
        parent_values=[],
        metadata={"mse": 0.2316, "poisson": 0.0370},
    )
    ctx = PromptBuilderContext(
        task="pancreas",
        problem_type="denoising_pancreas",
        core_parameters={"dataset": "pancreas", "target_value": 0.2316},
        language="python",
        tt_state=state,
        tt_target_metric=0.2316,
        tt_optimize_mode="minimize",
        current_program=state.code,
        program_metrics={"combined_score": state.value},
        template_variables={"MAX_RUNTIME": 530, "OPTIMIZE_MODE": "minimize"},
    )

    prompt = build_denoising_prompt(ctx)

    assert "Here is the current implementation:" in prompt
    assert denoising_upstream_source.MAGIC_FUNC.strip() in prompt
    assert "Current metrics (lower is better): MSE: 0.231600, Poisson: 0.037000" in prompt
    assert "Write your improved `magic_denoise` function." in prompt
    assert "return np.sqrt(X)" not in prompt


def test_legacy_non_builder_task_still_uses_diff_parser():
    gym = _make_gym(
        builder_ref=None,
        problem_type="denoising_pancreas",
        language="python",
    )
    gym.evaluator = _FakeEvaluator()
    parent = Program(id="parent", code="def denoise():\n    return None\n", language="python")
    response = "```python\ndef denoise():\n    return None\n```"

    result = asyncio.run(gym.response_scorer(response, parent))

    assert result.artifacts["error_type"] == "no_diff_blocks"
    assert gym.evaluator.seen_code is None


def test_builder_ref_language_dispatch_table_covers_tt_profiles():
    assert _BUILDER_REF_TO_LANGUAGE == {
        "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac1_prompt": "python",
        "openevolve_adapted.examples.ac_inequalities.prompt_builder:build_ac2_prompt": "python",
        "openevolve_adapted.examples.circle_packing.prompt_builder:build_circle_packing_prompt": "python",
        "openevolve_adapted.examples.erdos_min_overlap.prompt_builder:build_erdos_prompt": "python",
        "openevolve_adapted.examples.gpu_mode.prompt_builder:build_trimul_prompt": "python",
        "openevolve_adapted.examples.gpu_mode.prompt_builder:build_mla_decode_prompt": "python",
        "openevolve_adapted.examples.denoising.prompt_builder:build_denoising_prompt": "python",
        "openevolve_adapted.examples.ahc.prompt_builder:build_ahc039_prompt": "cpp",
        "openevolve_adapted.examples.ahc.prompt_builder:build_ahc058_prompt": "cpp",
    }


def test_codeblock_format_failure_has_specific_artifact():
    gym = _make_gym(
        builder_ref="openevolve_adapted.examples.ahc.prompt_builder:build_ahc058_prompt",
        problem_type="ahc058",
        language="cpp",
    )
    gym.evaluator = _FakeEvaluator()
    parent = Program(id="parent", code="int main() { return 0; }\n", language="cpp")

    result = asyncio.run(gym.response_scorer("plain text only", parent))

    assert result.artifacts["error_type"] == "no_code_block"
    assert result.artifacts["expected_language"] == "cpp"
    assert result.artifacts["response_length"] == len("plain text only")
    assert "combined_score" not in result.child_metrics
    assert result.child_metrics["reward"] == 0.0
    assert result.child_metrics["raw_score"] is None
    assert result.child_metrics["correctness"] == 0.0
    assert result.child_metrics["validity"] == 0.0
