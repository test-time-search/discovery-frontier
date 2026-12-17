"""Environment ownership policy for the canonical TT launch path."""

from __future__ import annotations

from collections.abc import Mapping


LEGACY_SELECTOR_ENV = frozenset(
    {
        "TT_DFT_CANDIDATE_POOL_MULTIPLIER",
        "TT_DFT_CANDIDATE_POOL_POLICY",
        "TT_LC_CANDIDATE_POOL_MULTIPLIER",
        "TT_LC_DEPTHS",
        "TT_LC_DEPTH_WEIGHT_POLICY",
        "TT_LC_COVERAGE_OBJECTIVE",
        "TT_CLC_MIN_DEPTH",
        "TT_CLC_MIN_SUBTREE_SPAN",
        "TT_CLC_KERNEL",
        "TT_CLC_PHI_NORMALIZATION",
        "TT_CLC_TRACE_FEATURE_MODE",
        "TT_LC_TRACE_SCOPE",
        "TT_LC_TRACE_TOPQ",
        "TT_LC_TRACE_MAX_ROWS_PER_ATTEMPT",
        "TT_LC_TRACE_MAX_ESTIMATED_BYTES_PER_ATTEMPT",
        "TT_LC_HARD_DUPLICATE_CONSTRAINT",
        "TT_LC_HARD_ANCESTOR_CONSTRAINT",
        "TT_FTBA_EVIDENCE_DEPTH_ORDER",
        "TT_FTBA_N_MIN",
        "TT_FTBA_N0",
        "TT_FTBA_PRIOR_STRENGTH_NU",
        "TT_FTBA_GLOBAL_CROSSING_MIN",
        "TT_FTBA_ALPHA0",
        "TT_FTBA_BETA0",
        "TT_FTBA_QHAT_TIE_EPS",
        "TT_FTBA_QHAT_DOMINANT_THRESHOLD",
        "TT_FTBA_HISTORY_WINDOW_ROLLOUTS",
        "TT_FTBA_CANDIDATE_POOL_POLICY",
        "TT_FTBA_QUALITY_PRIOR",
        "TT_FTBA_QUALITY_TRANSFORM",
        "TT_FTBA_DIST_CANDIDATE_POOL_POLICY",
        "TT_FTBA_DIST_CANDIDATE_POOL_MULTIPLIER",
        "TT_FTBA_DIST_EXPECTED_ROLLOUTS",
        "TT_FTBA_DIST_MIN_DEPTH",
        "TT_FTBA_DIST_MIN_HISTORY_BUNDLES",
        "TT_FTBA_DIST_MIN_REF_REWARDS",
        "TT_FTBA_DIST_QUALITY_TRANSFORM",
        "TT_FTBA_DIST_PARENT_PRIOR_TRANSFORM",
        "TT_FTBA_DIST_NO_LINEAGE_PRIOR_C",
        "TT_DFT_C",
        "TT_DFT_QUALITY_TRANSFORM",
        "TT_DFT_EXPECTED_ROLLOUTS",
        "TT_DFT_MIN_DEPTH",
        "TT_DFT_MIN_REF_REWARDS",
        "TT_DFT_PARENT_PRIOR_TRANSFORM",
        "TT_DFT_NO_LINEAGE_PRIOR_C",
        "TT_LC_DFT_RVB_CANDIDATE_POOL_POLICY",
        "TT_LC_DFT_RVB_COVERAGE_QUALITY",
        "SLIME_BACKEND",
    }
)

AMBIENT_SELECTOR_ENV = LEGACY_SELECTOR_ENV | frozenset(
    {
        "TT_PARENT_SELECTOR",
        "TT_PUCT_C",
        "TT_PUCT_NORMALIZATION",
        "TT_DFT_R_TARGET",
        "TT_DFT_FRONTIER_PRIOR_C",
        "TT_ALLOCATION_TYPE",
        "TT_LINEAGE_WEIGHTING",
        "TT_LC_LAMBDA",
        "TT_ALLOCATION_LAMBDA_POLICY_JSON",
    }
)

CANONICAL_OPTIONAL_SELECTOR_ENV = frozenset(
    {
        "TT_LC_LAMBDA",
        "TT_ALLOCATION_LAMBDA_POLICY_JSON",
        "TT_PUCT_C",
        "TT_PUCT_NORMALIZATION",
    }
)

EXPLICITLY_ABSENT_ENV = LEGACY_SELECTOR_ENV | frozenset(
    {"SMOKE_ISOLATE", *CANONICAL_OPTIONAL_SELECTOR_ENV}
)

INHERITED_SECRET = frozenset({"WANDB_API_KEY", "HUGGINGFACE_HUB_TOKEN"})

INHERITED_OPERATIONAL_KEYS = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "PATH",
        "PWD",
        "OLDPWD",
        "LANG",
        "LC_ALL",
        "TERM",
        "TMPDIR",
        "LD_LIBRARY_PATH",
        "LIBRARY_PATH",
        "CPATH",
        "PYTHONPATH",
        "PYTHONNOUSERSITE",
        "TT_CPU_SCIENTIFIC_DEPS",  # Explicit readonly dependency path, not backend selection.
        "MEGATRON_DIR",
        "MAMBA_ROOT_PREFIX",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "SLURM_CONF",
        "SCRATCH_BASE",
        "SLIME_ENV_NAME",
        "DEPS_ROOT",
        "DISCOVERY_DATA_ROOT",
        "WANDB_MODE",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "WANDB_CACHE_DIR",
        "WANDB_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_NCCL_BLOCKING_WAIT",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING",
        "SLIME_DESTROY_WORLD_PROCESS_GROUP",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "CMAKE_PREFIX_PATH",
        "PKG_CONFIG_PATH",
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "no_proxy",
    }
)

INHERITED_OPERATIONAL_PREFIXES = (
    "SLURM_",
    "MODULE",
    "LMOD_",
    "__LMOD_",
    "CONDA_",
    "MAMBA_",
    "CUDA_",
    "NCCL_",
    "UCX_",
    "TORCH_",
)


def inherited_environment(source: Mapping[str, str]) -> dict[str, str]:
    """Return only bootstrap-owned operational values and job-level secrets."""

    result: dict[str, str] = {}
    for key, value in source.items():
        if key in INHERITED_SECRET or key in INHERITED_OPERATIONAL_KEYS:
            result[key] = value
            continue
        if any(key.startswith(prefix) for prefix in INHERITED_OPERATIONAL_PREFIXES):
            result[key] = value
    return result


def assert_no_forbidden_selector_environment(source: Mapping[str, str]) -> None:
    leaked = sorted(key for key in source if key in AMBIENT_SELECTOR_ENV)
    if leaked:
        raise ValueError("ambient selector environment is forbidden: " + ", ".join(leaked))


def ownership_manifest(
    spec_owned_keys: set[str],
    *,
    include_lambda_policy: bool = False,
) -> dict[str, list[str]]:
    optional_selector_env = {
        "TT_LC_LAMBDA",
        "TT_PUCT_C",
        "TT_PUCT_NORMALIZATION",
    }
    if include_lambda_policy:
        optional_selector_env.add("TT_ALLOCATION_LAMBDA_POLICY_JSON")
    conditional_absent = optional_selector_env - spec_owned_keys
    explicitly_absent = (
        EXPLICITLY_ABSENT_ENV - CANONICAL_OPTIONAL_SELECTOR_ENV
    ) | conditional_absent
    return {
        "spec_owned": sorted(spec_owned_keys),
        "code_default_owned": ["train_backend=megatron"],
        "runtime_derived": [
            "GPUS_PER_NODE",
            "HAS_NVLINK",
            "MASTER_ADDR",
            "NCCL_NVLS_ENABLE",
            "RAY_TMP_DIR",
        ],
        "inherited_operational": sorted(INHERITED_OPERATIONAL_KEYS),
        "inherited_secret": sorted(INHERITED_SECRET),
        "explicitly_absent": sorted(explicitly_absent),
    }
