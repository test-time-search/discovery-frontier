"""Pure parent-selection algorithms used by the evolving-gym runtime."""

from .contracts import (
    AllocationTraceRow,
    BundleEvidence,
    CandidateSnapshot,
    DFTSelectionRequest,
    DFTSelectionResult,
    ScoredCandidate,
    SelectionDiagnostics,
)
from .allocation import (
    CANONICAL_ALLOCATION_TYPES,
    COVERAGE_ALLOCATION_TYPES,
    PROBLEM_ROOT_ID,
    PROBLEM_ROOT_TOPOLOGY_POLICY,
)
from .lambda_policy import (
    LambdaContext,
    LambdaPolicySpec,
    LambdaResolution,
    parse_lambda_policy,
    parse_lambda_policy_json,
    resolve_lambda,
)
from .ranking import (
    CANDIDATE_POOL_POLICY_FULL_SOURCE,
    dft_quality_ranking_key,
    select_dft_parents,
)

__all__ = [
    "BundleEvidence",
    "AllocationTraceRow",
    "CandidateSnapshot",
    "DFTSelectionRequest",
    "DFTSelectionResult",
    "ScoredCandidate",
    "SelectionDiagnostics",
    "dft_quality_ranking_key",
    "select_dft_parents",
    "PROBLEM_ROOT_ID",
    "PROBLEM_ROOT_TOPOLOGY_POLICY",
    "COVERAGE_ALLOCATION_TYPES",
    "CANONICAL_ALLOCATION_TYPES",
    "CANDIDATE_POOL_POLICY_FULL_SOURCE",
    "LambdaContext",
    "LambdaPolicySpec",
    "LambdaResolution",
    "parse_lambda_policy",
    "parse_lambda_policy_json",
    "resolve_lambda",
]
