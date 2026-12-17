from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tools.tt_canonical_selector import common as artifact_common
from tools.tt_canonical_selector import derive as canonical_derive
from tools.tt_canonical_selector import plot
from tools.tt_canonical_selector import replay as replay_source
from tools.tt_canonical_selector import verify as artifact_verify
from tools.tt_canonical_selector.plot_style import PlotConfig, integer_log_ticks
from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture


SOURCE_PROFILE = "sha256:" + "1" * 64
MAX_PROFILE = "sha256:" + "a" * 64
SECOND_PROFILE = "sha256:" + "b" * 64


def _registry(run_ids: tuple[str, ...] = ("run/A",)) -> dict[str, object]:
    return {
        "profiles": [
            {
                "profile_id": MAX_PROFILE,
                "display_label": "linear",
                "canonical_profile": {
                    "dataset_scope": "online_execution",
                    "formula_id": "dft_two_branch_exact_mean_v1",
                    "k": 8,
                    "pool_multiplier": 8,
                    "frontier_prior_c": 0.5,
                    "total_rollouts": 2,
                    "analysis_geometry_id": "shared_problem_root_generated_ancestors_phi_inside_v1",
                },
            }
        ],
        "runs": [
            {
                "run_id": run_id,
                "label": f"rep{index}",
                "family": "erdos",
                "task_profile": "erdos",
                "model": "qwen",
                "baseline_semantics": "tt",
                "raw_score_provenance": "synthetic_objective",
                "failure_raw_score_semantics": "failed_scores_are_null",
                "evaluated_profile_ids": [MAX_PROFILE],
            }
            for index, run_id in enumerate(run_ids)
        ],
    }


def _base(run_id: str, rollout: int) -> dict[str, object]:
    return {
        "dataset_scope": "online_execution",
        "evidence_kind": "production_recompute",
        "run_id": run_id,
        "source_profile_id": SOURCE_PROFILE,
        "evaluated_profile_id": MAX_PROFILE,
        "rollout_id": rollout,
        "attempt_uuid": f"attempt-{rollout}",
        "selection_batch_id": f"batch-{rollout}",
    }


def _online_rows(run_ids: tuple[str, ...] = ("run/A",)) -> dict[str, list[dict[str, object]]]:
    rows: dict[str, list[dict[str, object]]] = {basename: [] for basename in artifact_common.ONLINE_CORE_PAYLOAD_FILES if basename.endswith(".jsonl")}
    for run_index, run_id in enumerate(run_ids):
        for rollout in range(2):
            common = _base(run_id, rollout)
            rows["quality_parity.jsonl"].append({**common, "parity_pass": True})
            rows["selection_sets.jsonl"].append(
                {
                    **common,
                    "source_quality_branch_fractions": {"exact": 0.25 + 0.1 * rollout, "prior": 0.75 - 0.1 * rollout},
                    "topm_quality_branch_fractions": {"exact": 0.5, "prior": 0.5},
                    "selected_quality_branch_fractions": {"exact": 0.75, "prior": 0.25},
                    "selected_exact_evidence_fraction": 0.75,
                }
            )
            lineage = [f"initial-private-{run_index}", f"candidate-{run_index}-{rollout}"]
            rows["source_tree_rollout_metrics.jsonl"].append(
                {
                    **common,
                    "archive_node_count": 10 + rollout,
                    "archive_edge_count": 9 + rollout,
                    "new_node_count": 1,
                    "cumulative_node_count": 10 + rollout,
                    "mean_historical_depth": 1.5 + rollout,
                    "max_historical_depth": 2 + rollout,
                    "mean_branching_factor": 1.2,
                    "leaf_count": 7,
                    "internal_node_count": 3,
                }
            )
            rows["source_tree_candidate_metrics.jsonl"].append(
                {
                    **common,
                    "candidate_state_id": lineage[-1],
                    "historical_lineage_path": lineage,
                    "historical_depth": 1,
                    "canonical_source_rank": rollout + 1,
                    "canonical_pool_rank": rollout,
                    "selected_slot": rollout,
                }
            )
            rows["source_genealogy_pairs.jsonl"].append({**common, "left_slot": 0, "right_slot": 1, "genealogy_relation": "sibling", "genealogy_distance": 2})
            rows["tree_selected_metrics.jsonl"].append({**common, "mean_historical_depth": 1.5, "canonical_source_rank": rollout + 1, "selected_slot": rollout})
            rows["selected_genealogy_pairs.jsonl"].append({**common, "evidence_kind": "online_evaluated_genealogy", "left_slot": 0, "right_slot": 1, "genealogy_relation": "sibling", "genealogy_distance": 2})
            rows[artifact_common.MAX_ROLLOUT_FILE].append(
                {
                    **common,
                    "actual_effective_lambda": rollout / 1,
                    "actual_max_gain": 0.01 + 0.01 * run_index,
                    "actual_quality_regret": 0.02,
                    "actual_entry_count": 1,
                    "actual_exit_count": 1,
                    "actual_set_overlap": 0.75,
                    "actual_slot_changes": 2,
                }
            )
            rows["outcome_trajectory.jsonl"].append(
                {
                    **{key: value for key, value in common.items() if key != "evaluated_profile_id"},
                    "evaluated_profile_id": None,
                    "direction_best_raw": 0.381 - 0.00001 * rollout,
                    "cumulative_direction_best_raw": 0.381 - 0.00001 * rollout,
                }
            )
            rows["critical_path_recall.jsonl"].append({**common, "event_found": True, "source_chain_status": "complete_to_initial", "critical_path_recall": 0.5 + 0.1 * rollout})
            rows["selection_members.jsonl"].append({**common, "candidate_state_id": lineage[-1], "selected_slot": rollout})
            rows["semantic_feature_vectors.jsonl"].append({**common, "candidate_state_id": lineage[-1], "phi": []})
            rows["allocation_trace.jsonl"].append({**common, "selector_slot": rollout, "candidate_state_id": lineage[-1]})
    return rows


def _write_artifact(
    path: Path,
    *,
    schema: str,
    artifact_kind: str,
    payload_schemas: dict[str, str],
    run_ids: tuple[str, ...] = ("run/A",),
    rows: dict[str, list[dict[str, object]]] | None = None,
    extra_manifest: dict[str, object] | None = None,
) -> None:
    rows = _online_rows(run_ids) if rows is None else rows
    publisher = artifact_common.ArtifactPublisher(
        path,
        schema_version=schema,
        tool_version="synthetic_test",
        payload_schemas=payload_schemas,
        manifest_fields={
            "artifact_kind": artifact_kind,
            "dataset_scope": "online_execution" if schema == plot.ONLINE_SCHEMA else "observed_archive_replay",
            **(extra_manifest or {}),
        },
    )
    publisher.start()
    for basename in payload_schemas:
        if basename == "run_registry.json":
            publisher.write_json(basename, _registry(run_ids))
        elif basename == "summary.json":
            publisher.write_json(basename, {"run_count": len(run_ids)})
        else:
            publisher.write_jsonl(basename, rows.get(basename, []))
    publisher.complete(
        artifact_id_excluded_fields=(
            artifact_common.ARTIFACT_ID_EXCLUDED_FIELDS_BY_SCHEMA[schema]
        )
    )


def _args(command: str, **values: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "command": command,
        "config": json.dumps({"formats": ["svg", "pdf"]}),
        "figure": [],
        "reference_line": [],
        "reference_band": [],
        "tail_inset_start": None,
        "tail_inset_end": None,
    }
    return argparse.Namespace(**{**defaults, **values})


def _publish_outcome_leaf(
    path: Path,
    *,
    source_path: Path | None = None,
    outcome_series: plot.OutcomeSeries | None = None,
) -> dict[str, object]:
    config = PlotConfig(formats=("svg",))
    series = [
        outcome_series
        or plot.OutcomeSeries(
            "A",
            "run/A",
            ((0, 1.0), (1, 0.9)),
            ((0, 1.0), (1, 0.9)),
            "minimize",
            "raw_run",
        )
    ]
    return plot._publish(
        plot.RenderRequest(
            command="outcomes",
            out_dir=path,
            figures=(),
            config=config,
            artifacts=(),
            bindings=(
                {
                    "label": "A",
                    "run_id": "run/A",
                    "series_sha256": plot.outcome_series_sha256(series[0]),
                    "source_kind": "raw_run",
                    "source_path": str(
                        (source_path or path.parent / "raw-audit").resolve()
                    ),
                },
            ),
            renderers={
                "observed_raw_score": lambda: plot._render_outcomes(series, config)
            },
        )
    )


def test_raw_outcome_identity_is_path_free_and_value_bound(tmp_path: Path) -> None:
    first = _publish_outcome_leaf(
        tmp_path / "first",
        source_path=tmp_path / "remote-a" / "raw",
    )
    moved = _publish_outcome_leaf(
        tmp_path / "moved",
        source_path=tmp_path / "remote-b" / "same-raw",
    )
    changed = _publish_outcome_leaf(
        tmp_path / "changed",
        source_path=tmp_path / "remote-b" / "same-raw",
        outcome_series=plot.OutcomeSeries(
            "A",
            "run/A",
            ((0, 1.0), (1, 0.8)),
            ((0, 1.0), (1, 0.8)),
            "minimize",
            "raw_run",
        ),
    )
    assert first["artifact_id"] == moved["artifact_id"]
    assert first["artifact_id"] != changed["artifact_id"]


def test_raw_outcome_plotting_consumes_canonical_outcome_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_root = (tmp_path / "resolved-audit").resolve()
    view = plot.canonical_evidence.ObservedOutcomeView(
        source_root=source_root,
        run_id="run/canonical-view",
        rollout_best=((0, 4.0), (1, 2.0)),
        cumulative_best=((0, 4.0), (1, 2.0)),
        direction="minimize",
        metric_identity=(
            ("family", "synthetic"),
            ("task_profile", "task-v1"),
            ("raw_score_provenance", "objective-v1"),
            ("failure_raw_score_semantics", "failure-null"),
            ("raw_score_direction", "minimize"),
            ("total_rollouts", 2),
        ),
        display_metadata=(("model", "model-a"), ("baseline_semantics", "ranked")),
        historical_provenance=(("adapter_id", "execution_evidence_v2_canonical_dft"),),
    )
    calls: list[tuple[Path, int, str]] = []

    def adapt(path: Path, total_rollouts: int, direction: str) -> object:
        calls.append((path, total_rollouts, direction))
        return view

    monkeypatch.setattr(plot.canonical_evidence, "adapt_observed_outcome_run", adapt)
    series = plot._raw_outcome(
        "display-label",
        tmp_path / "raw-run",
        total_rollouts=2,
        direction="minimize",
    )

    assert calls == [(tmp_path / "raw-run", 2, "minimize")]
    assert series.run_id == view.run_id
    assert series.rollout_best == view.rollout_best
    assert series.cumulative_best == view.cumulative_best
    assert series.raw_score_signature == view.metric_identity
    assert series.display_metadata == view.display_metadata
    assert series.source_root == source_root


def test_raw_outcome_plotting_reads_v2(tmp_path: Path) -> None:
    run = _canonical_dft_v2_fixture(tmp_path / "v2")
    series = plot._raw_outcome("full", run, total_rollouts=1, direction="minimize")

    assert series.run_id == "parity-run"
    assert series.rollout_best == ((0, 0.125),)
    assert series.cumulative_best == series.rollout_best
    assert series.source_root == run.resolve()
    signature = dict(series.raw_score_signature)
    assert signature["raw_score_direction"] == "minimize"
    assert signature["raw_score_provenance"] == "objective-v1"
    assert signature["total_rollouts"] == 1

    with pytest.raises(plot.PlotError, match="direction.*conflicts"):
        plot._raw_outcome("full", run, total_rollouts=1, direction="maximize")


def test_presentation_modules_do_not_import_raw_io_or_replay_business_logic() -> None:
    forbidden = {
        "tools.tt_audit_io",
        "tools.tt_canonical_selector.replay",
    }
    for module_path in (
        Path(plot.__file__),
        Path(plot.__file__).with_name("inspect.py"),
        Path(plot.__file__).with_name("plot_style.py"),
    ):
        source = module_path.read_text(encoding="utf-8")
        imported: set[str] = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
                imported.update(
                    f"{node.module}.{alias.name}" for alias in node.names
                )
        assert not (imported & forbidden), module_path
        assert "batch_audit_v1." not in source, module_path


def test_log2_axis_has_integer_step_labels() -> None:
    positions, labels = integer_log_ticks([0, 1, 2, 3, 4, 9, 19, 49])
    assert positions[0] == 0
    assert labels == ["0", "1", "2", "4", "9", "19", "29", "49"]
    assert all("." not in label for label in labels)


def test_online_run_is_one_run_and_records_missing_capabilities(tmp_path: Path) -> None:
    audit = tmp_path / "audit"
    figures = tmp_path / "figures"
    _write_artifact(
        audit,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
        run_ids=("run/A", "run/B"),
    )
    manifest = plot._execute_online_run(
        _args(
            "online-run",
            audit_dir=audit,
            run_id="run/A",
            out_dir=figures,
            figure=["archive_tree_growth", "archive_tree_snapshot", "parent_bundle_outcomes"],
        )
    )
    assert manifest["status"] == "complete"
    assert manifest["artifact_kind"] == "canonical_online_figures"
    assert manifest["not_available_figures"] == [{"figure_id": "parent_bundle_outcomes", "reason": "parent-bundle evidence is unavailable"}]
    assert not (figures / "parent_bundle_outcomes.svg").exists()
    svg = (figures / "archive_tree_snapshot.svg").read_text(encoding="utf-8")
    ET.fromstring(svg)
    assert "run/B" not in svg
    assert "initial-private" not in svg
    assert "virtual root" in svg
    assert "bootstrap identities are structural only" in svg
    assert (figures / "archive_tree_growth.pdf").read_bytes().startswith(b"%PDF")
    verified = artifact_verify.verify_artifact(figures)
    assert verified["manifest"] == plot.PLOT_MANIFEST
    assert verified["payload_count"] == 4


def test_replay_run_renders_bound_max_and_ranked_without_outcome_claims(
    tmp_path: Path,
) -> None:
    raw_run = _canonical_dft_v2_fixture(tmp_path / "raw")
    source = tmp_path / "source"
    replay_source.main(
        [
            "pack",
            "--run",
            f"rep={raw_run}",
            "--total-rollouts",
            "1",
            "--out-dir",
            str(source),
        ]
    )
    audit = tmp_path / "audit"
    canonical_derive.main(
        [
            "replay",
            "--source-dir",
            str(source),
            "--max-lambda-policy",
            'maximum={"type":"constant","value":0.5}',
            "--out-dir",
            str(audit),
        ]
    )

    source_registry = artifact_common.read_json(source / "run_registry.json")
    run_id = source_registry["runs"][0]["run_id"]
    audit_registry = artifact_common.read_json(audit / "run_registry.json")
    profile_by_type = {
        profile["canonical_profile"]["allocation_type"]: profile["profile_id"]
        for profile in audit_registry["profiles"]
        if profile["canonical_profile"].get("profile_kind")
        == "evaluated_allocation"
        and profile["canonical_profile"].get("allocation_type")
        in {"ranked_topk", "max"}
    }
    assert set(profile_by_type) == {"ranked_topk", "max"}

    figures = tmp_path / "figures"
    manifest = plot._execute_replay_run(
        _args(
            "replay-run",
            source_dir=source,
            audit_dir=audit,
            run_id=run_id,
            profile_id=[profile_by_type["ranked_topk"], profile_by_type["max"]],
            out_dir=figures,
            figure=[
                "historical_source_tree_structure",
                "policy_set_and_slot_changes",
                "quality_allocation_tradeoff",
                "lambda_allocation_intervention",
            ],
            config=json.dumps({"formats": ["svg"]}),
        )
    )
    assert manifest["status"] == "complete"
    assert manifest["not_available_figures"] == []
    assert len(manifest["source_bindings"]) == 2

    historical = (
        figures / "historical_source_tree_structure.svg"
    ).read_text(encoding="utf-8")
    set_changes = (figures / "policy_set_and_slot_changes.svg").read_text(
        encoding="utf-8"
    )
    tradeoff = (figures / "quality_allocation_tradeoff.svg").read_text(
        encoding="utf-8"
    )
    intervention = (figures / "lambda_allocation_intervention.svg").read_text(
        encoding="utf-8"
    )
    for payload in (historical, set_changes, tradeoff, intervention):
        ET.fromstring(payload)
    assert "Frozen observed archive" in historical
    assert "Replay policies do not change any panel" in historical
    assert "Observed archive allocation replay" in set_changes
    assert "no counterfactual tree growth" in set_changes
    assert "no raw-score or causal-performance claim" in tradeoff
    assert "not counterfactual final score" in intervention
    assert "Max allocation replay" in intervention
    assert "set-value gain is measured on the frozen archive" in intervention
    verified = artifact_verify.verify_artifact(figures)
    assert verified["artifact_kind"] == "canonical_replay_figures"
    assert verified["payload_count"] == 4


def test_selected_figure_does_not_decode_unrequested_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = tmp_path / "audit"
    figures = tmp_path / "figures"
    rows = _online_rows(("run/A",))
    rows["allocation_trace.jsonl"] *= 200
    _write_artifact(
        audit,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
        rows=rows,
    )
    decoded: list[str] = []
    original = artifact_common.iter_verified_jsonl

    def guarded(artifact, basename):
        decoded.append(basename)
        if basename == "allocation_trace.jsonl":
            raise AssertionError("unrequested allocation trace was decoded")
        yield from original(artifact, basename)

    monkeypatch.setattr(artifact_common, "iter_verified_jsonl", guarded)
    manifest = plot._execute_online_run(
        _args(
            "online-run",
            audit_dir=audit,
            run_id="run/A",
            out_dir=figures,
            figure=["archive_tree_growth"],
        )
    )
    assert manifest["status"] == "complete"
    assert decoded == ["source_tree_rollout_metrics.jsonl"]


def test_artifact_rows_stream_filter_and_project_without_table_cache(
    tmp_path: Path,
) -> None:
    audit = tmp_path / "audit"
    rows = _online_rows(("run/A", "run/B"))
    irrelevant = {
        **rows["source_tree_candidate_metrics.jsonl"][0],
        "evaluated_profile_id": SECOND_PROFILE,
        "candidate_state_id": "wrong-profile",
    }
    rows["source_tree_candidate_metrics.jsonl"].append(irrelevant)
    _write_artifact(
        audit,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
        run_ids=("run/A", "run/B"),
        rows=rows,
    )
    data = plot._load_artifact(audit, schema=plot.ONLINE_SCHEMA)
    iterator = data.iter_rows(
        "source_tree_candidate_metrics.jsonl",
        run_id="run/A",
        profiles={MAX_PROFILE},
        fields=("run_id", "candidate_state_id"),
    )
    assert iter(iterator) is iterator
    selected = list(iterator)
    assert selected == [
        {
            "run_id": "run/A",
            "candidate_state_id": "candidate-0-0",
        },
        {
            "run_id": "run/A",
            "candidate_state_id": "candidate-0-1",
        },
    ]
    assert data.tables == {}


def test_publish_stages_and_closes_each_figure_before_rendering_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    live = 0
    maximum_live = 0

    class FakeFigure:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakePyplot:
        @staticmethod
        def close(figure: FakeFigure) -> None:
            nonlocal live
            events.append(f"close:{figure.name}")
            live -= 1

    def renderer(name: str):
        def render() -> FakeFigure:
            nonlocal live, maximum_live
            assert live == 0
            live += 1
            maximum_live = max(maximum_live, live)
            events.append(f"render:{name}")
            return FakeFigure(name)

        return render

    def save(figure: FakeFigure, path: Path, _format: str, _config) -> None:
        events.append(f"save:{figure.name}")
        path.write_bytes(figure.name.encode("ascii"))

    monkeypatch.setattr(plot, "matplotlib_modules", lambda: (None, FakePyplot))
    monkeypatch.setattr(plot, "_save_figure", save)
    manifest = plot._publish(
        plot.RenderRequest(
            command="online-compare",
            out_dir=tmp_path / "figures",
            figures=(
                "quality_evidence_comparison",
                "tree_structure_comparison",
            ),
            config=PlotConfig(formats=("svg",)),
            artifacts=(),
            bindings=(),
            renderers={
                "quality_evidence_comparison": renderer("first"),
                "tree_structure_comparison": renderer("second"),
            },
        )
    )
    assert manifest["status"] == "complete"
    assert maximum_live == 1
    assert live == 0
    assert events == [
        "render:first",
        "save:first",
        "close:first",
        "render:second",
        "save:second",
        "close:second",
    ]


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_render_failure_preserves_old_complete_leaf_and_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    figures = tmp_path / "figures"
    _publish_outcome_leaf(figures)
    manifest_before = (figures / plot.PLOT_MANIFEST).read_bytes()
    figure_before = (figures / "observed_raw_score.svg").read_bytes()
    staging_paths: list[Path] = []
    temporary_directory = plot.tempfile.TemporaryDirectory

    def tracked_temporary_directory(*args, **kwargs):
        temporary = temporary_directory(*args, **kwargs)
        staging_paths.append(Path(temporary.name))
        return temporary

    def fail_render():
        raise error_type("synthetic render failure")

    monkeypatch.setattr(
        plot.tempfile, "TemporaryDirectory", tracked_temporary_directory
    )
    with pytest.raises(error_type, match="synthetic render failure"):
        plot._publish(
            plot.RenderRequest(
                command="outcomes",
                out_dir=figures,
                figures=("observed_raw_score",),
                config=PlotConfig(formats=("svg",)),
                artifacts=(),
                bindings=(),
                renderers={"observed_raw_score": fail_render},
            )
        )
    assert (figures / plot.PLOT_MANIFEST).read_bytes() == manifest_before
    assert (figures / "observed_raw_score.svg").read_bytes() == figure_before
    assert staging_paths and all(not path.exists() for path in staging_paths)


def test_outcome_render_has_rollout_and_best_series_reference_and_inset(tmp_path: Path) -> None:
    config = plot.parse_config(
        json.dumps(
            {
                "formats": ["svg", "pdf"],
                "reference_lines": [{"label": "paper", "value": 0.3809}],
                "tail_inset_start": 1,
            }
        )
    )
    series = [
        plot.OutcomeSeries(
            label="repA",
            run_id="A",
            rollout_best=((0, 0.381), (1, 0.38095), (2, 0.38093)),
            cumulative_best=((0, 0.381), (1, 0.38095), (2, 0.38093)),
            direction="minimize",
            source_kind="raw_run",
        ),
        plot.OutcomeSeries(
            label="repB",
            run_id="B",
            rollout_best=((0, 0.3811), (1, 0.3810), (2, 0.38094)),
            cumulative_best=((0, 0.3811), (1, 0.3810), (2, 0.38094)),
            direction="minimize",
            source_kind="raw_run",
        ),
    ]
    manifest = plot._publish(
        plot.RenderRequest(
            command="outcomes",
            out_dir=tmp_path / "figures",
            figures=(),
            config=config,
            artifacts=(),
            bindings=(),
            renderers={"observed_raw_score": lambda: plot._render_outcomes(series, config)},
        )
    )
    assert manifest["status"] == "complete"
    svg = (tmp_path / "figures" / "observed_raw_score.svg").read_text(encoding="utf-8")
    ET.fromstring(svg)
    assert "rollout-best" in svg
    assert "best-so-far" in svg
    assert "paper: 0.3809000000" in svg
    assert "Tail: steps 1-2" in svg
    assert "best=0.3809300000" in svg
    figure = plot._render_outcomes(series, config)
    try:
        assert len(figure.axes) == 2  # trajectory and summary rail
        assert len(figure.axes[0].child_axes) == 1  # tail inset
        assert not any("best=" in text.get_text() for text in figure.axes[0].texts)
        assert any("best=" in text.get_text() for text in figure.axes[1].texts)
        assert all(tick.get_text().isdigit() for tick in figure.axes[0].get_xticklabels())
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_compare_aggregates_each_run_before_plotting_and_facets_signatures(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_artifact(
        first,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
        run_ids=("run/A",),
    )
    _write_artifact(
        second,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
        run_ids=("run/B",),
    )
    # Altering run metadata makes the signatures incompatible; the renderer
    # must facet them instead of pooling node rows.
    data_a = plot._load_artifact(first, schema=plot.ONLINE_SCHEMA)
    data_b = plot._load_artifact(second, schema=plot.ONLINE_SCHEMA)
    data_b.registry["runs"][0]["model"] = "other-model"
    figure = plot._comparison_lines(
        "depth",
        [
            plot.CompareSelection("A", data_a, "run/A", frozenset({MAX_PROFILE})),
            plot.CompareSelection("B", data_b, "run/B", frozenset({MAX_PROFILE})),
        ],
        "source_tree_rollout_metrics.jsonl",
        "max_historical_depth",
        PlotConfig(formats=("svg",)),
    )
    assert len(figure.axes) == 2


def test_online_frontier_compare_preserves_rollout_best_and_best_so_far(
    tmp_path: Path,
) -> None:
    selections: list[plot.CompareSelection] = []
    for label, run_id, step_values in (
        ("A", "run/A", (0.2, 0.4)),
        ("B", "run/B", (0.3, 0.6)),
    ):
        root = tmp_path / label
        rows = _online_rows((run_id,))
        rows["frontier_curves.jsonl"] = [
            {
                **_base(run_id, rollout),
                "step_reward_max": value,
                "max_reward_up_to_step": max(step_values[: rollout + 1]),
            }
            for rollout, value in enumerate(step_values)
        ]
        payloads = {
            **artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
            artifact_common.FRONTIER_CURVES_FILE: (artifact_common.ALL_AUDIT_PAYLOAD_SCHEMAS[artifact_common.FRONTIER_CURVES_FILE]),
        }
        _write_artifact(
            root,
            schema=plot.ONLINE_SCHEMA,
            artifact_kind="canonical_online_audit",
            payload_schemas=payloads,
            run_ids=(run_id,),
            rows=rows,
        )
        data = plot._load_artifact(root, schema=plot.ONLINE_SCHEMA)
        selections.append(plot.CompareSelection(label, data, run_id, frozenset({MAX_PROFILE})))
    figure = plot._frontier_comparison(selections, PlotConfig(formats=("svg",)))
    try:
        axis = figure.axes[0]
        labels = {item.get_label() for item in [*axis.collections, *axis.lines]}
        assert {
            "A rollout-best",
            "A best-so-far",
            "B rollout-best",
            "B best-so-far",
            "equal-run best-so-far mean",
        } <= labels
        assert "rollout-best" in axis.texts[0].get_text()
        assert "best-so-far" in axis.texts[0].get_text()
        assert all("." not in item.get_text() for item in axis.get_xticklabels())
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_cleanup_preserves_unknown_and_config_does_not_touch_input(tmp_path: Path) -> None:
    out = tmp_path / "figures"
    series = [plot.OutcomeSeries("A", "A", ((0, 1.0),), ((0, 1.0),), "minimize", "raw_run")]
    for formats in (("svg", "pdf"), ("svg",)):
        config = PlotConfig(formats=formats)
        plot._publish(
            plot.RenderRequest(
                command="outcomes",
                out_dir=out,
                figures=(),
                config=config,
                artifacts=(),
                bindings=(),
                renderers={"observed_raw_score": lambda config=config: plot._render_outcomes(series, config)},
            )
        )
        (out / "user-note.txt").write_text("keep", encoding="utf-8")
    assert not (out / "observed_raw_score.pdf").exists()
    assert (out / "user-note.txt").read_text(encoding="utf-8") == "keep"


def test_unified_verify_accepts_complete_plot_leaf(tmp_path: Path) -> None:
    figures = tmp_path / "figures"
    manifest = _publish_outcome_leaf(figures)
    result = artifact_verify.verify_artifact(figures)
    assert result == {
        "artifact_kind": "canonical_outcome_comparison_figures",
        "manifest": plot.PLOT_MANIFEST,
        "payload_count": 1,
        "root": str(figures.resolve()),
        "schema_version": plot.FIGURE_SCHEMAS["outcomes"],
        "status": "verified",
    }
    assert manifest["artifact_id"].startswith("sha256:")


def test_unified_verify_rejects_wrong_diagnostic_artifact_kind(tmp_path: Path) -> None:
    root = tmp_path / "online"
    _write_artifact(
        root,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
    )
    manifest_path = root / artifact_common.MANIFEST_FILE
    manifest = artifact_common.read_json(manifest_path)
    manifest["artifact_kind"] = "canonical_replay_audit"
    manifest["artifact_id"] = artifact_common.semantic_artifact_id(manifest)
    artifact_common.atomic_write_json(manifest_path, manifest)
    with pytest.raises(
        artifact_common.CanonicalSelectorError,
        match="diagnostic artifact_kind mismatch",
    ):
        artifact_verify.verify_artifact(root)


def test_unified_verify_rejects_tampered_incomplete_ambiguous_and_unsafe_plot_leaf(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    _publish_outcome_leaf(base)

    cases: list[tuple[str, str]] = [
        ("tampered", "bytes/hash"),
        ("in-progress", "not complete"),
        ("ambiguous", "ambiguous authoritative manifests"),
        ("unsafe", "safe basename"),
        ("bad-config-hash", "render_config_sha256"),
        ("bad-binding", "raw fields mismatch"),
        ("bad-kind", "command/schema/kind/tool"),
        ("bad-payload-schema", "payload schema mismatch"),
        ("bad-owned-set", "basename sets differ"),
        ("bad-artifact-id", "artifact_id mismatch"),
        ("bad-svg-format", "invalid SVG"),
    ]
    for case, error in cases:
        leaf = tmp_path / case
        shutil.copytree(base, leaf)
        manifest_path = leaf / plot.PLOT_MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if case == "tampered":
            (leaf / "observed_raw_score.svg").write_bytes(b"tampered")
        elif case == "in-progress":
            manifest["status"] = "in_progress"
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "ambiguous":
            artifact_common.atomic_write_json(
                leaf / artifact_common.MANIFEST_FILE, {"status": "complete"}
            )
        elif case == "unsafe":
            manifest["payloads"][0]["basename"] = "../escape.svg"
            manifest["owned_files"] = ["../escape.svg"]
            manifest["cleanup_owned_files"] = ["../escape.svg"]
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-config-hash":
            manifest["render_config_sha256"] = "0" * 64
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-binding":
            del manifest["source_bindings"][0]["run_id"]
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-kind":
            manifest["artifact_kind"] = "canonical_online_figures"
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-payload-schema":
            manifest["payloads"][0]["schema"] = "pdf_figure_v1"
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-owned-set":
            manifest["owned_files"] = []
            manifest["cleanup_owned_files"] = []
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-artifact-id":
            manifest["artifact_id"] = "sha256:" + "0" * 64
            artifact_common.atomic_write_json(manifest_path, manifest)
        elif case == "bad-svg-format":
            payload = leaf / "observed_raw_score.svg"
            payload.write_bytes(b"not an svg")
            manifest["payloads"][0]["byte_count"] = payload.stat().st_size
            manifest["payloads"][0]["sha256"] = hashlib.sha256(
                payload.read_bytes()
            ).hexdigest()
            artifact_common.atomic_write_json(manifest_path, manifest)
        with pytest.raises(artifact_common.CanonicalSelectorError, match=error):
            artifact_verify.verify_artifact(leaf)


def test_parser_exposes_exact_five_local_entrypoints() -> None:
    parser = plot._build_parser()
    action = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    assert set(action.choices) == {
        "online-run",
        "replay-run",
        "outcomes",
        "online-compare",
        "replay-compare",
    }


def test_replay_source_and_audit_input_leaves_must_be_disjoint(tmp_path: Path) -> None:
    source = tmp_path / "source"
    nested_audit = source / "audit"
    nested_audit.mkdir(parents=True)
    with pytest.raises(plot.PlotError, match="input leaves overlap"):
        plot._validate_disjoint_input_leaves(
            (("source", source), ("audit", nested_audit))
        )

    sibling_audit = tmp_path / "audit"
    sibling_audit.mkdir()
    assert plot._validate_disjoint_input_leaves(
        (("source", source), ("audit", sibling_audit))
    ) == (source.resolve(), sibling_audit.resolve())

    alias = tmp_path / "audit-alias"
    alias.symlink_to(sibling_audit, target_is_directory=True)
    with pytest.raises(plot.PlotError, match="may not be a symlink"):
        plot._validate_disjoint_input_leaves(
            (("source", source), ("audit", alias))
        )


def test_replay_binding_requires_exact_hash_and_signature() -> None:
    source_artifact_id = "sha256:" + "1" * 64
    source = plot.ArtifactData(
        Path("/source"),
        plot.REPLAY_SOURCE_SCHEMA,
        {
            "artifact_id": source_artifact_id,
            "compatibility_signature_id": "sig",
        },
        {"runs": []},
        {},
        {},
        "a" * 64,
    )
    audit = plot.ArtifactData(
        Path("/audit"),
        plot.REPLAY_AUDIT_SCHEMA,
        {},
        {"runs": []},
        {},
        {},
        "b" * 64,
    )
    with pytest.raises(plot.PlotError, match="source manifest"):
        plot._assert_replay_binding(source, audit)
    audit.manifest["source_manifest_sha256"] = "a" * 64
    with pytest.raises(plot.PlotError, match="semantic source artifact"):
        plot._assert_replay_binding(source, audit)
    audit.manifest["source_artifact_id"] = source_artifact_id
    with pytest.raises(plot.PlotError, match="compatibility_signature_id"):
        plot._assert_replay_binding(source, audit)
    audit.manifest["compatibility_signature_id"] = "sig"
    plot._assert_replay_binding(source, audit)


def test_module_cli_without_pythonpath(tmp_path: Path) -> None:
    audit = tmp_path / "audit"
    figures = tmp_path / "figures"
    _write_artifact(
        audit,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
    )
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.tt_canonical_selector.plot",
            "online-run",
            "--audit-dir",
            str(audit),
            "--run-id",
            "run/A",
            "--figure",
            "archive_tree_growth",
            "--config",
            '{"formats":["svg"]}',
            "--out-dir",
            str(figures),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((figures / plot.PLOT_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    content = (figures / "archive_tree_growth.svg").read_bytes()
    payload = manifest["payloads"][0]
    assert payload["sha256"] == hashlib.sha256(content).hexdigest()
    ET.fromstring(content)
    verified = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.tt_canonical_selector.verify",
            "--input-dir",
            str(figures),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verified.returncode == 0, verified.stderr
    verified_result = json.loads(verified.stdout)
    assert verified_result["status"] == "verified"
    assert verified_result["manifest"] == plot.PLOT_MANIFEST


def test_outcome_comparison_rejects_incompatible_raw_score_signatures(
    tmp_path: Path,
) -> None:
    signature = {
        "family": "erdos",
        "task_profile": "erdos_min_overlap",
        "model": "qwen",
        "baseline_semantics": "tt",
        "raw_score_provenance": "objective-v1",
        "failure_raw_score_semantics": "failure-null",
        "raw_score_direction": "minimize",
        "total_rollouts": 2,
    }
    first = plot.OutcomeSeries(
        "A",
        "A",
        ((0, 1.0),),
        ((0, 1.0),),
        "minimize",
        "raw_run",
        plot._raw_score_signature(signature, context="A"),
    )
    changed = {**signature, "task_profile": "different-task"}
    second = plot.OutcomeSeries(
        "B",
        "B",
        ((0, 1.0),),
        ((0, 1.0),),
        "minimize",
        "raw_run",
        plot._raw_score_signature(changed, context="B"),
    )
    with pytest.raises(plot.PlotError, match="incompatible"):
        plot._validate_outcome_signatures([first, second])


def test_portable_outcome_signature_requires_metric_semantics(tmp_path: Path) -> None:
    source = plot.ArtifactData(
        tmp_path,
        plot.REPLAY_SOURCE_SCHEMA,
        {"raw_score_direction": "minimize"},
        {
            "runs": [
                {
                    "run_id": "run/A",
                    "label": "A",
                    "family": "erdos",
                    "task_profile": "erdos",
                    "model": "qwen",
                    "baseline_semantics": "tt",
                }
            ]
        },
        {},
        {
            "outcome_trajectory.jsonl": [
                {
                    "run_id": "run/A",
                    "rollout_id": 0,
                    "direction_best_raw": 1.0,
                    "cumulative_direction_best_raw": 1.0,
                }
            ]
        },
        "a" * 64,
    )
    with pytest.raises(plot.PlotError, match="raw_score_provenance"):
        plot._artifact_outcome("A", source, "run/A", total_rollouts=1, direction="minimize")


def test_outcome_signature_allows_model_and_selector_baseline_comparison() -> None:
    shared = {
        "family": "erdos",
        "task_profile": "erdos_min_overlap",
        "raw_score_provenance": "objective-v1",
        "failure_raw_score_semantics": "failure-null",
        "raw_score_direction": "minimize",
        "total_rollouts": 50,
    }
    first = plot.OutcomeSeries(
        "ranked",
        "run/ranked",
        ((0, 1.0),),
        ((0, 1.0),),
        "minimize",
        "raw_run",
        plot._raw_score_signature(
            {**shared, "model": "qwen", "baseline_semantics": "ranked"},
            context="ranked",
        ),
    )
    second = plot.OutcomeSeries(
        "maximum",
        "run/maximum",
        ((0, 1.0),),
        ((0, 1.0),),
        "minimize",
        "raw_run",
        plot._raw_score_signature(
            {**shared, "model": "other-model", "baseline_semantics": "max"},
            context="maximum",
        ),
    )
    plot._validate_outcome_signatures([first, second])


def test_outcome_sources_reject_duplicate_root_and_logical_run(tmp_path: Path) -> None:
    first = plot.OutcomeSeries("A", "same", ((0, 1.0),), ((0, 1.0),), "minimize", "raw_run")
    second = plot.OutcomeSeries("B", "same", ((0, 1.0),), ((0, 1.0),), "minimize", "raw_run")
    with pytest.raises(plot.PlotError, match="logical run_id"):
        plot._validate_unique_outcome_sources([first, second], [tmp_path / "first", tmp_path / "second"])
    second = plot.OutcomeSeries("B", "other", ((0, 1.0),), ((0, 1.0),), "minimize", "raw_run")
    with pytest.raises(plot.PlotError, match="raw audit root"):
        plot._validate_unique_outcome_sources([first, second], [tmp_path / "same", tmp_path / "same"])


def test_first_exact_reselection_figure_preserves_winner_curse_panels() -> None:
    rows = [
        {
            "run_id": "run/A",
            "rollout_id": 2,
            "first_exact_tail_mean": 0.7,
            "next_exact_tail_mean": 0.6,
            "first_to_next_exact_delta": -0.1,
            "next_exact_observation_censored": False,
            "next_exact_reselection_rollout_id": 5,
            "exact_reselection_censored": False,
            "first_exact_selected_outcome": 0.8,
            "next_exact_reselection_outcome": 0.7,
            "first_to_next_reselection_outcome_delta": -0.1,
            "selection_conditioned": True,
            "winner_curse_is_causal": False,
        },
        {
            "run_id": "run/A",
            "rollout_id": 3,
            "next_exact_observation_censored": True,
            "exact_reselection_censored": True,
        },
    ]
    figure = plot._first_exact_reselection_figure(rows, PlotConfig(formats=("svg",)), run_id="run/A")
    assert [axis.get_title(loc="left") for axis in figure.axes] == [
        "Exact-evidence update",
        "Reselection timing",
        "Selection-conditioned winner's curse",
    ]
    assert any("not causal" in text.get_text() for text in figure.texts)


def test_parent_outcome_redundancy_uses_joint_crossing_and_lift() -> None:
    pairs = [
        {
            "run_id": "run/A",
            "eligible_outcome_pair": True,
            "left_direction_best_raw": 0.4,
            "right_direction_best_raw": 0.5,
            "raw_score_direction": "minimize",
        }
    ]
    crossings = [
        {
            "run_id": "run/A",
            "threshold_index": 0,
            "threshold": 0.45,
            "raw_score_direction": "minimize",
            "joint_crossing_rate": 0.2,
            "independent_baseline": 0.1,
            "at_least_one_crossing_rate": 0.6,
            "joint_crossing_lift": 2.0,
            "conditional_cross_given_one_cross": 1 / 3,
            "unique_endpoint_crossing_rate": 0.5,
            "pearson_corr_slot_ordered": 0.25,
        }
    ]
    figure = plot._parent_outcome_redundancy_figure(pairs, crossings, PlotConfig(formats=("svg",)), run_id="run/A")
    assert {axis.get_title(loc="left") for axis in figure.axes} == {
        "Observed selected-parent outcomes",
        "Joint crossing vs independence",
        "Lift over independent baseline",
        "Conditional crossing and endpoint rate",
    }
    assert any("non-IID" in text.get_text() for text in figure.texts)


def test_genealogy_separates_evaluated_profiles_and_deduplicates_quality_baseline() -> None:
    common = {
        "run_id": "run/A",
        "rollout_id": 0,
        "attempt_uuid": "attempt",
        "selection_batch_id": "batch",
        "left_slot": 0,
        "right_slot": 1,
        "left_candidate_state_id": "left",
        "right_candidate_state_id": "right",
    }
    rows = [
        {
            **common,
            "evaluated_profile_id": MAX_PROFILE,
            "evidence_kind": "replay_evaluated_genealogy",
            "genealogy_relation": "siblings",
            "genealogy_distance": 2,
        },
        {
            **common,
            "evaluated_profile_id": SECOND_PROFILE,
            "evidence_kind": "replay_evaluated_genealogy",
            "genealogy_relation": "cousins",
            "genealogy_distance": 4,
        },
        *[
            {
                **common,
                "evaluated_profile_id": profile,
                "evidence_kind": "replay_quality_topk_genealogy_baseline",
                "genealogy_relation": "siblings",
                "genealogy_distance": 2,
            }
            for profile in (MAX_PROFILE, SECOND_PROFILE)
        ],
    ]
    figure = plot._genealogy_structure(
        rows,
        PlotConfig(formats=("svg",)),
        run_id="run/A",
        replay=True,
        profile_labels={MAX_PROFILE: "linear", SECOND_PROFILE: "sigmoid"},
    )
    legend_labels = [text.get_text() for axis in figure.axes if axis.get_legend() is not None for text in axis.get_legend().get_texts()]
    assert legend_labels.count("quality Top-K baseline") == 3
    assert "linear · evaluated" in legend_labels
    assert "sigmoid · evaluated" in legend_labels


def test_replay_tree_snapshot_overlays_readable_policy_labels() -> None:
    candidates = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "candidate_state_id": "candidate-a",
            "historical_lineage_path": ["initial-a", "candidate-a"],
        },
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "candidate_state_id": "candidate-b",
            "historical_lineage_path": ["initial-b", "candidate-b"],
        },
    ]
    overlays = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "candidate_state_id": "candidate-a",
            "evaluated_profile_id": MAX_PROFILE,
        },
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "candidate_state_id": "candidate-b",
            "evaluated_profile_id": SECOND_PROFILE,
        },
    ]
    figure = plot._tree_snapshot(
        candidates,
        PlotConfig(formats=("svg",)),
        run_id="run/A",
        replay=True,
        overlay_rows=overlays,
        profile_labels={MAX_PROFILE: "linear", SECOND_PROFILE: "sigmoid"},
    )
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert "linear selected" in labels
    assert "sigmoid selected" in labels
    assert any("do not change this frozen tree" in text.get_text() for text in figure.texts)


def test_quality_calibration_keeps_q_exact_count_and_branch_panels() -> None:
    rows = [
        {
            "run_id": "run/A",
            "q_dft": 0.4 + index / 10,
            "sampler_reward_mean": 0.5 + index / 20,
            "exact_evidence_count": index,
            "quality_branch": "observed_reuse" if index else "frontier_prior",
        }
        for index in range(3)
    ]
    summaries = [
        {
            "run_id": "run/A",
            "calibration_group": "exact_count",
            "group_value": 1,
            "quality_branch": "all",
            "mean_prediction": 0.5,
            "mean_outcome": 0.55,
            "record_count": 1,
        }
    ]
    figure = plot._quality_outcome_calibration_figure(rows, summaries, PlotConfig(formats=("svg",)), run_id="run/A")
    assert [axis.get_title(loc="left") for axis in figure.axes] == [
        "Selected q vs observed outcome",
        "Exact-count calibration",
        "Quality-branch calibration",
    ]


def test_sampler_retention_keeps_event_reasons_and_buffer_trajectory() -> None:
    rows = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "event_index": index,
            "retention_action": action,
            "buffer_size_before": 10 + index,
            "buffer_size_after": 11 + index,
        }
        for index, action in enumerate(("inserted", "duplicate_reject", "topk_per_parent_flush"))
    ]
    figure = plot._sampler_retention_figure(rows, PlotConfig(formats=("svg",)), run_id="run/A")
    assert [axis.get_title(loc="left") for axis in figure.axes] == [
        "Retention actions by reason",
        "Observed buffer trajectory (no event-row averaging)",
    ]
    legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert set(legend) == {"inserted", "duplicate reject", "topk per parent flush"}


def test_candidate_fate_keeps_false_and_censored_cohorts() -> None:
    rows = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "source_rank": 9,
            "later_selected": True,
            "lookahead_censored": False,
            "selection_delay_rollouts": 3,
            "later_bundle_direction_best_raw": 0.4,
            "later_bundle_sampler_reward_max": 0.8,
        },
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "source_rank": 9,
            "later_selected": False,
            "lookahead_censored": False,
        },
        {
            "run_id": "run/A",
            "rollout_id": 49,
            "source_rank": 10,
            "later_selected": False,
            "lookahead_censored": True,
        },
    ]
    figure = plot._candidate_fate_figure(rows, PlotConfig(formats=("svg",)), run_id="run/A")
    try:
        assert [axis.get_title(loc="left") for axis in figure.axes] == [
            "Fate rate by source rank",
            "Fate rate by source rollout",
            "Selection delay (realized only)",
            "Observed raw score (realized only)",
            "Observed sampler reward (realized only)",
            "Cohort accounting",
        ]
        annotation = " ".join(text.get_text() for text in figure.texts)
        assert "All 3" in annotation
        assert "not-later-selected=2" in annotation
        assert "right-censored=1" in annotation
        rank_lines = {line.get_label(): list(line.get_ydata()) for line in figure.axes[0].lines}
        assert rank_lines["later-selection rate"] == [0.5, 0.0]
        assert rank_lines["right-censoring rate"] == [0.0, 1.0]
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_subtree_decay_uses_explicit_primary_threshold_and_rates() -> None:
    rows = [
        {
            "run_id": "run/A",
            "subtree_depth": 4,
            "position_in_subtree": position,
            "threshold_index": 0,
            "threshold": 0.4,
            "threshold_source": "configured_raw_score_threshold",
            "threshold_basis_available": True,
            "new_subtree_best": new_best,
            "new_crossing": new_crossing,
            "delta_subtree_best_improvement": delta,
        }
        for position, new_best, new_crossing, delta in (
            (1, True, False, None),
            (2, False, False, None),
            (2, True, True, 0.02),
        )
    ]
    figure = plot._subtree_outcome_decay_figure(rows, PlotConfig(formats=("svg",)), run_id="run/A")
    try:
        assert [axis.get_title(loc="left") for axis in figure.axes[:3]] == [
            "New-subtree-best rate",
            "First threshold-crossing rate",
            "New-best improvement magnitude",
        ]
        annotation = " ".join(text.get_text() for text in figure.texts)
        assert "threshold[0]=0.4" in annotation
        assert "observed first crossings=1/3" in annotation
        assert "not causal" in annotation
        assert list(figure.axes[0].images[0].get_array()[0]) == [1.0, 0.5]
        assert list(figure.axes[1].images[0].get_array()[0]) == [0.0, 0.5]
        assert not figure.axes[0].lines
        assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()] == [
            "1",
            "2",
        ]
    finally:
        plot.matplotlib_modules()[1].close(figure)

    zero_crossing = plot._subtree_outcome_decay_figure(
        [{**row, "new_crossing": False} for row in rows],
        PlotConfig(formats=("svg",)),
        run_id="run/A",
    )
    try:
        assert any("0 observed crossings" in text.get_text() for text in zero_crossing.axes[1].texts)
    finally:
        plot.matplotlib_modules()[1].close(zero_crossing)

    unavailable = plot._subtree_outcome_decay_figure(
        [
            {
                "run_id": "run/A",
                "subtree_depth": 4,
                "position_in_subtree": 1,
                "threshold_basis_available": False,
            }
        ],
        PlotConfig(formats=("svg",)),
        run_id="run/A",
    )
    assert isinstance(unavailable, plot.NotAvailable)


def test_quality_composition_deduplicates_profile_attestations_and_sorts_steps() -> None:
    rows = []
    for profile in (MAX_PROFILE, SECOND_PROFILE):
        for rollout, frontier in ((2, 0.5), (0, 1.0), (1, 0.75)):
            common = {
                "run_id": "run/A",
                "rollout_id": rollout,
                "evaluated_profile_id": profile,
                "source_quality_branch_fractions": {
                    "frontier_prior": frontier,
                    "observed_reuse": 1.0 - frontier,
                },
                "topm_quality_branch_fractions": {
                    "frontier_prior": frontier,
                    "observed_reuse": 1.0 - frontier,
                },
            }
            # Selected evidence belongs to one actual profile in online data.
            if profile == MAX_PROFILE:
                common["selected_quality_branch_fractions"] = {
                    "frontier_prior": frontier,
                    "observed_reuse": 1.0 - frontier,
                }
            rows.append(common)
    figure = plot._quality_composition(rows, PlotConfig(formats=("svg",)), run_id="run/A")
    try:
        assert [axis.get_title(loc="left") for axis in figure.axes] == [
            "Source archive",
            "Top-M pool",
            "Selected parents",
        ]
        for axis in figure.axes:
            for line in axis.lines:
                x = list(line.get_xdata())
                assert len(x) == len(set(x)) == 3
                assert x == sorted(x)
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_quality_composition_rejects_conflicting_profile_duplicates() -> None:
    rows = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "evaluated_profile_id": profile,
            "source_quality_branch_fractions": {
                "frontier_prior": frontier,
                "observed_reuse": 1.0 - frontier,
            },
        }
        for profile, frontier in ((MAX_PROFILE, 0.5), (SECOND_PROFILE, 0.75))
    ]
    with pytest.raises(plot.PlotError, match="scope/profile rows cannot be pooled"):
        plot._quality_composition(rows, PlotConfig(formats=("svg",)), run_id="run/A")


def test_max_only_metrics_feed_generic_and_max_specific_plots() -> None:
    max_row = {
        **_base("run/A", 0),
        "actual_effective_lambda": 0.5,
        "actual_max_gain": 0.125,
        "actual_quality_regret": 0.02,
        "actual_entry_count": 1,
        "actual_exit_count": 1,
        "actual_set_overlap": 0.75,
        "actual_slot_changes": 2,
        "selected_quality_branch_fractions": {
            "frontier_prior": 0.25,
            "observed_reuse": 0.75,
        },
    }
    data = plot.ArtifactData(
        root=Path("/synthetic/max-only"),
        schema=plot.ONLINE_SCHEMA,
        manifest={"schema_version": plot.ONLINE_SCHEMA},
        registry=_registry(),
        summary={},
        tables={
            artifact_common.MAX_ROLLOUT_FILE: (max_row,),
        },
        manifest_sha256="0" * 64,
    )
    generic = plot._allocation_metric_rows(data, run_id="run/A")
    assert len(generic) == 1
    assert generic[0]["actual_allocator_type"] == "max"
    assert generic[0]["actual_allocator_gain"] == 0.125

    figure = plot._online_renderers(
        data, "run/A", PlotConfig(formats=("svg",))
    )["max_intervention_effect"]()
    try:
        assert not isinstance(figure, plot.NotAvailable)
        labels = {axis.get_ylabel() for axis in figure.axes}
        assert "actual max gain" in labels
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_candidate_position_has_rank_archive_index_and_percentile_panels() -> None:
    rows = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "attempt_uuid": "attempt",
            "selection_batch_id": "batch",
            "candidate_state_id": f"candidate-{index}",
            "canonical_source_rank": index + 1,
            "canonical_pool_rank": index if index < 2 else None,
            "archive_index": archive_index,
            "archive_position_percentile": index / 2,
            "historical_depth": index + 1,
            "selected_slot": 0 if index == 0 else None,
        }
        for index, archive_index in enumerate((10, 20, 40))
    ]
    figure = plot._candidate_position(rows, PlotConfig(formats=("svg",)), run_id="run/A")
    try:
        assert [axis.get_title(loc="left") for axis in figure.axes] == [
            "Source rank × genealogy depth",
            "Archive index × genealogy depth",
            "Archive percentile × genealogy depth",
        ]
        assert "ordinal by archive_index" in figure.axes[2].get_xlabel()
        labels = {text.get_text() for text in figure.axes[0].get_legend().get_texts()}
        assert labels == {"source", "Candidate pool", "selected"}
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_compare_equal_run_mean_is_not_candidate_row_weighted(tmp_path: Path) -> None:
    def data(run_id: str, values: list[float]) -> plot.ArtifactData:
        registry = _registry((run_id,))
        return plot.ArtifactData(
            tmp_path / run_id.replace("/", "-"),
            plot.ONLINE_SCHEMA,
            {"dataset_scope": "online_execution", "raw_score_direction": "minimize"},
            registry,
            {},
            {
                "table.jsonl": [
                    {
                        "run_id": run_id,
                        "rollout_id": 0,
                        "evaluated_profile_id": MAX_PROFILE,
                        "metric": value,
                    }
                    for value in values
                ]
            },
            "a" * 64,
        )

    first = data("run/A", [1.0, 1.0, 1.0, 1.0])
    second = data("run/B", [3.0])
    figure = plot._comparison_lines(
        "metric",
        [
            plot.CompareSelection("A", first, "run/A", frozenset({MAX_PROFILE})),
            plot.CompareSelection("B", second, "run/B", frozenset({MAX_PROFILE})),
        ],
        "table.jsonl",
        "metric",
        PlotConfig(formats=("svg",)),
    )
    mean_line = next(line for line in figure.axes[0].lines if line.get_label() == "equal-run mean")
    assert list(mean_line.get_ydata()) == [2.0]


def test_compare_signature_facets_allocator_type_but_not_lambda_policy() -> None:
    third_profile = "sha256:" + "c" * 64
    canonical_base = {
        "dataset_scope": "observed_archive_replay",
        "formula_id": "dft_two_branch_exact_mean_v1",
        "k": 8,
        "pool_multiplier": 8,
        "frontier_prior_c": 0.5,
        "total_rollouts": 2,
        "analysis_geometry_id": "shared_problem_root_generated_ancestors_phi_inside_v1",
    }
    data = plot.ArtifactData(
        root=Path("/synthetic/allocator-facets"),
        schema=plot.REPLAY_AUDIT_SCHEMA,
        manifest={
            "dataset_scope": "observed_archive_replay",
            "raw_score_direction": "minimize",
        },
        registry={
            "profiles": [
                {
                    "profile_id": MAX_PROFILE,
                    "canonical_profile": {
                        **canonical_base,
                        "allocation_type": "max",
                        "lambda_policy": {"type": "constant", "value": 0.2},
                    },
                },
                {
                    "profile_id": SECOND_PROFILE,
                    "canonical_profile": {
                        **canonical_base,
                        "allocation_type": "ranked_topk",
                        "lambda_policy": None,
                    },
                },
                {
                    "profile_id": third_profile,
                    "canonical_profile": {
                        **canonical_base,
                        "allocation_type": "max",
                        "lambda_policy": {"type": "constant", "value": 0.8},
                    },
                },
            ],
            "runs": [
                {
                    "run_id": "run/A",
                    "label": "rep",
                    "family": "erdos",
                    "task_profile": "erdos",
                    "model": "qwen",
                    "baseline_semantics": "tt",
                }
            ],
        },
        summary={},
        tables={},
        manifest_sha256="0" * 64,
    )

    maximum = plot._compare_signature(
        plot.CompareSelection("maximum", data, "run/A", frozenset({MAX_PROFILE}))
    )
    ranked = plot._compare_signature(
        plot.CompareSelection("ranked", data, "run/A", frozenset({SECOND_PROFILE}))
    )
    max_other_lambda = plot._compare_signature(
        plot.CompareSelection("maximum-2", data, "run/A", frozenset({third_profile}))
    )

    assert maximum != ranked
    assert maximum == max_other_lambda


def test_dynamic_run_subsets_change_registry_but_not_input_order_values(
    tmp_path: Path,
) -> None:
    def selection(label: str, run_id: str, value: float) -> plot.CompareSelection:
        data = plot.ArtifactData(
            tmp_path / run_id.replace("/", "-"),
            plot.ONLINE_SCHEMA,
            {"dataset_scope": "online_execution", "raw_score_direction": "minimize"},
            _registry((run_id,)),
            {},
            {
                "table.jsonl": [
                    {
                        "run_id": run_id,
                        "rollout_id": 0,
                        "evaluated_profile_id": MAX_PROFILE,
                        "metric": value,
                    }
                ]
            },
            "a" * 64,
        )
        return plot.CompareSelection(label, data, run_id, frozenset({MAX_PROFILE}))

    a, b, c = (
        selection("A", "run/A", 1.0),
        selection("B", "run/B", 3.0),
        selection("C", "run/C", 5.0),
    )
    figures = [plot._comparison_lines("metric", subset, "table.jsonl", "metric", PlotConfig(formats=("svg",))) for subset in ([a, b], [b, a], [b, c])]
    means = [list(next(line for line in figure.axes[0].lines if line.get_label() == "equal-run mean").get_ydata()) for figure in figures]
    assert means == [[2.0], [2.0], [4.0]]
    legend_sets = [{text.get_text() for text in figure.axes[0].get_legend().get_texts()} for figure in figures]
    assert {"A", "B"} <= legend_sets[0]
    assert {"B", "C"} <= legend_sets[2]


def test_plot_consumers_reject_missing_online_and_source_core_payloads(
    tmp_path: Path,
) -> None:
    online = tmp_path / "online"
    incomplete_online = {key: value for key, value in artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS.items() if key != artifact_common.SOURCE_PARENT_SELECTIONS_FILE}
    _write_artifact(
        online,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=incomplete_online,
    )
    with pytest.raises(plot.PlotError, match="source_parent_selections"):
        plot._load_artifact(online, schema=plot.ONLINE_SCHEMA)

    source = tmp_path / "source"
    incomplete_source = {key: value for key, value in replay_source.REPLAY_SOURCE_PAYLOAD_SCHEMAS.items() if key != replay_source.SOURCE_CANDIDATES_FILE}
    publisher = artifact_common.ArtifactPublisher(
        source,
        schema_version=plot.REPLAY_SOURCE_SCHEMA,
        tool_version="synthetic_test",
        payload_schemas=incomplete_source,
        manifest_fields={
            "artifact_kind": "canonical_replay_source",
            "dataset_scope": "observed_archive_replay",
        },
    )
    publisher.start()
    for basename in incomplete_source:
        if basename == "run_registry.json":
            publisher.write_json(basename, _registry())
        elif basename == "summary.json":
            publisher.write_json(basename, {"run_count": 1})
        else:
            publisher.write_jsonl(basename, [])
    publisher.complete(
        artifact_id_excluded_fields=(
            artifact_common.ARTIFACT_ID_EXCLUDED_FIELDS_BY_SCHEMA[
                plot.REPLAY_SOURCE_SCHEMA
            ]
        )
    )
    with pytest.raises(plot.PlotError, match="source_candidates"):
        plot._load_source(source)


@pytest.mark.parametrize(
    ("basename", "legacy_schema"),
    (
        (
            artifact_common.CANDIDATE_FATE_FILE,
            "canonical_selector_candidate_fate_v2",
        ),
        (
            artifact_common.SUBTREE_OUTCOME_DECAY_FILE,
            "canonical_selector_subtree_outcome_decay_v2",
        ),
        (
            artifact_common.FIRST_EXACT_RESELECTION_FILE,
            "canonical_selector_first_exact_reselection_v2",
        ),
    ),
)
def test_plot_rejects_legacy_optional_schema_after_semantic_upgrade(tmp_path: Path, basename: str, legacy_schema: str) -> None:
    current = tmp_path / "current"
    current_payloads = {
        **artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
        basename: artifact_common.ALL_AUDIT_PAYLOAD_SCHEMAS[basename],
    }
    _write_artifact(
        current,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas=current_payloads,
    )
    assert plot._load_artifact(current, schema=plot.ONLINE_SCHEMA).root == current

    legacy = tmp_path / "legacy"
    _write_artifact(
        legacy,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas={
            **artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
            basename: legacy_schema,
        },
    )
    with pytest.raises(plot.PlotError, match="mismatched optional payload"):
        plot._load_artifact(legacy, schema=plot.ONLINE_SCHEMA)


@pytest.mark.parametrize(
    ("basename", "retired_schema"),
    (
        (
            artifact_common.SELECTION_MEMBERS_FILE,
            "canonical_selector_selection_members_v2",
        ),
        (
            artifact_common.SELECTED_GENEALOGY_PAIRS_FILE,
            "canonical_selector_selected_genealogy_pairs_v2",
        ),
    ),
)
def test_plot_rejects_retired_core_leaf_schemas(
    tmp_path: Path, basename: str, retired_schema: str
) -> None:
    root = tmp_path / "retired-leaf"
    _write_artifact(
        root,
        schema=plot.ONLINE_SCHEMA,
        artifact_kind="canonical_online_audit",
        payload_schemas={
            **artifact_common.ONLINE_CORE_PAYLOAD_SCHEMAS,
            basename: retired_schema,
        },
    )
    with pytest.raises(plot.PlotError, match="payload schema mismatch"):
        plot._load_artifact(root, schema=plot.ONLINE_SCHEMA)


def test_replay_figure_registry_has_no_policy_outcome_or_tree_growth() -> None:
    joined = " ".join(plot.REPLAY_RUN_FIGURES)
    assert "raw_score" not in joined
    assert "outcome" not in joined
    assert "tree_growth" not in joined


def test_plot_artifact_identity_binds_request_content_na_and_tool_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bindings = (
        {
            "artifact_id": "sha256:" + "1" * 64,
            "artifact_kind": "canonical_online_audit",
            "manifest_sha256": "a" * 64,
            "profiles": [],
            "run_id": "run/A",
            "schema_version": plot.ONLINE_SCHEMA,
            "label": "A",
        },
        {
            "artifact_id": "sha256:" + "2" * 64,
            "artifact_kind": "canonical_online_audit",
            "manifest_sha256": "b" * 64,
            "profiles": [],
            "run_id": "run/B",
            "schema_version": plot.ONLINE_SCHEMA,
            "label": "B",
        },
    )
    payloads = [
        {
            "basename": "quality_evidence_comparison.svg",
            "byte_count": 10,
            "record_count": 1,
            "schema": "svg_figure_v1",
            "sha256": "c" * 64,
        }
    ]
    config = PlotConfig(formats=("svg",)).semantic_object()
    kwargs = {
        "command": "online-compare",
        "render_config": config,
        "source_bindings": bindings,
        "requested_figures": ("quality_evidence_comparison",),
        "payloads": payloads,
        "not_available_figures": (),
    }
    identity = plot.plot_artifact_id(**kwargs)
    assert plot.canonical_source_bindings(bindings) == plot.canonical_source_bindings(
        reversed(bindings)
    )
    assert identity == plot.plot_artifact_id(
        **{**kwargs, "source_bindings": tuple(reversed(bindings))}
    )
    assert identity != plot.plot_artifact_id(
        **{
            **kwargs,
            "requested_figures": (
                "quality_evidence_comparison",
                "tree_structure_comparison",
            ),
            "not_available_figures": (
                {
                    "figure_id": "tree_structure_comparison",
                    "reason": "not available",
                },
            ),
        }
    )
    changed_payload = [{**payloads[0], "sha256": "d" * 64}]
    assert identity != plot.plot_artifact_id(
        **{**kwargs, "payloads": changed_payload}
    )
    monkeypatch.setattr(plot, "PLOT_TOOL_VERSION", "different-tool-version")
    assert identity != plot.plot_artifact_id(**kwargs)


def test_merged_render_config_is_revalidated() -> None:
    args = _args(
        "outcomes",
        config=json.dumps(
            {
                "formats": ["svg"],
                "tail_inset_start": 1,
                "tail_inset_end": 2,
            }
        ),
        tail_inset_start=3,
    )
    with pytest.raises(plot.StyleError, match="tail_inset_end"):
        plot._config_for(args)
    with pytest.raises(plot.StyleError, match="display_order entries must be unique"):
        plot.parse_config('{"display_order":["A","A"]}')


def test_parent_bundle_and_frontier_sensitivity_use_dedicated_panels() -> None:
    bundles = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "q_dft": 0.6,
            "quality_branch": "observed_reuse",
            "sampler_reward_min": 0.1,
            "sampler_reward_mean": 0.4,
            "sampler_reward_max": 0.8,
            "raw_score_min": 0.35,
            "raw_score_mean": 0.4,
            "raw_score_max": 0.45,
            "bundle_complete": True,
            "expected_child_count": 4,
            "finite_reward_count": 4,
            "infra_error_count": 0,
        }
    ]
    bundle_figure = plot._parent_bundle_outcomes_figure(
        bundles, PlotConfig(formats=("svg",)), run_id="run/A"
    )
    try:
        assert [axis.get_title(loc="left") for axis in bundle_figure.axes] == [
            "Parent q vs reward mean (range shown)",
            "Parent q vs raw-score mean (range shown)",
            "Bundle evidence completeness",
        ]
        assert bundle_figure.axes[0].get_ylabel() == "Observed sampler reward"
        assert bundle_figure.axes[1].get_ylabel() == "Observed raw score"
    finally:
        plot.matplotlib_modules()[1].close(bundle_figure)

    sensitivity = [
        {
            "run_id": "run/A",
            "rollout_id": rollout,
            "frontier_prior_c_test": prior,
            "set_overlap_count": overlap,
            "actual_selected_state_ids": ["a", "b"],
            "hypothetical_quality_topk_state_ids": ["a", "b"],
        }
        for rollout, prior, overlap in ((0, 0.25, 1), (1, 0.25, 2), (0, 0.5, 2))
    ]
    sensitivity_figure = plot._frontier_prior_sensitivity_figure(
        sensitivity, PlotConfig(formats=("svg",)), run_id="run/A"
    )
    try:
        assert [axis.get_title(loc="left") for axis in sensitivity_figure.axes] == [
            "Overlap count by prior",
            "Overlap fraction by prior",
            "Sensitivity over source rollout",
        ]
        assert any(
            "not a counterfactual" in text.get_text()
            for text in sensitivity_figure.texts
        )
    finally:
        plot.matplotlib_modules()[1].close(sensitivity_figure)


def test_critical_retention_keeps_profile_threshold_and_auditability() -> None:
    rows = [
        {
            "run_id": "run/A",
            "evaluated_profile_id": profile,
            "threshold_index": threshold_index,
            "threshold": 0.4 - 0.1 * threshold_index,
            "event_found": event_found,
            "source_chain_status": status,
            "complete_chain_recall": recall,
        }
        for profile, threshold_index, event_found, status, recall in (
            (MAX_PROFILE, 0, True, "complete_to_initial", 1.0),
            (MAX_PROFILE, 1, False, None, None),
            (SECOND_PROFILE, 0, True, "missing_generation_record", None),
            (SECOND_PROFILE, 1, True, "complete_to_initial", 0.0),
        )
    ]
    figure = plot._critical_retention(
        rows,
        PlotConfig(formats=("svg",), display_order=("sigmoid", "linear")),
        run_id="run/A",
        profile_labels={MAX_PROFILE: "linear", SECOND_PROFILE: "sigmoid"},
    )
    try:
        assert [tick.get_text() for tick in figure.axes[0].get_yticklabels()] == [
            "sigmoid",
            "linear",
        ]
        annotations = {text.get_text() for text in figure.axes[0].texts}
        assert "no event" in annotations
        assert "missing\ngeneration\nrecord" in annotations
        assert {text.get_text() for text in figure.axes[1].get_legend().get_texts()} == {
            "quantified",
            "unresolved",
            "no event",
        }
    finally:
        plot.matplotlib_modules()[1].close(figure)


def test_historical_tree_structure_and_snapshot_layout_are_structural(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rollout_rows = [
        {
            "run_id": "run/A",
            "rollout_id": rollout,
            "archive_candidate_count": 3 + rollout,
            "tree_edge_count": 2 + rollout,
            "new_node_count": 1,
            "cumulative_node_count": 3 + rollout,
            "mean_historical_depth": 2.0,
            "max_historical_depth": 3,
            "mean_branching_factor": 1.5,
            "leaf_count": 2,
            "internal_node_count": 1,
        }
        for rollout in range(2)
    ]
    structure = plot._historical_tree_structure(
        rollout_rows, PlotConfig(formats=("svg",)), run_id="run/A"
    )
    try:
        assert [axis.get_title(loc="left") for axis in structure.axes[:5]] == [
            "Observed archive size",
            "Observed tree growth",
            "Historical genealogy depth",
            "Branching factor",
            "Leaf / internal composition",
        ]
    finally:
        plot.matplotlib_modules()[1].close(structure)

    monkeypatch.setattr(plot, "TREE_SNAPSHOT_BACKGROUND_EDGE_LIMIT", 1)
    candidates = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "candidate_state_id": leaf,
            "archive_index": archive_index,
            "historical_lineage_path": ["initial", branch, leaf],
            "selected_slot": 0 if leaf == "a-leaf" else None,
        }
        for archive_index, branch, leaf in (
            (0, "a", "a-leaf"),
            (1, "b", "b-leaf"),
            (2, "c", "c-leaf"),
        )
    ]
    snapshot = plot._tree_snapshot(
        candidates,
        PlotConfig(formats=("svg",)),
        run_id="run/A",
        replay=False,
    )
    try:
        assert snapshot.axes[0].get_xlabel().startswith(
            "Deterministic genealogy leaf order"
        )
        annotation = " ".join(text.get_text() for text in snapshot.texts)
        assert "Background edges shown 1/4" in annotation
        assert "all bootstrap and selected/retrospective paths are retained" in annotation
        # root->initial plus the two selected-path edges plus one sampled edge
        assert len(snapshot.axes[0].lines) == 4
    finally:
        plot.matplotlib_modules()[1].close(snapshot)


def test_display_order_applies_to_mechanism_and_compare_overlays() -> None:
    rows = [
        {
            "run_id": "run/A",
            "rollout_id": 0,
            "evaluated_profile_id": profile,
            "metric": value,
        }
        for profile, value in ((MAX_PROFILE, 1.0), (SECOND_PROFILE, 2.0))
    ]
    config = PlotConfig(
        formats=("svg",), display_order=("sigmoid", "linear")
    )
    mechanism = plot._mechanism_lines(
        "metric",
        rows,
        ("metric",),
        config,
        run_id="run/A",
        profiles={MAX_PROFILE, SECOND_PROFILE},
        profile_labels={MAX_PROFILE: "linear", SECOND_PROFILE: "sigmoid"},
    )
    try:
        assert [line.get_label() for line in mechanism.axes[0].lines if not line.get_label().startswith("_")] == [
            "sigmoid",
            "linear",
        ]
    finally:
        plot.matplotlib_modules()[1].close(mechanism)
