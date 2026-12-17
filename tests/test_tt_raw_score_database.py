"""Database reporting and artifact storage preserve their source semantics."""

import json
from types import SimpleNamespace

import pytest

from openevolve.config import DatabaseConfig
from openevolve.database import Program, ProgramDatabase
from openevolve.evolving_gym.gym_recorder import GymRecorder


def database(mode="minimize"):
    db = ProgramDatabase(DatabaseConfig(
        num_islands=2,
        population_size=2,
        archive_size=2,
        disable_population_pruning=True,
        migration_enabled=False,
    ))
    if mode is not None:
        db.configure_tt_objective(mode)
    return db


def program(name, raw, correctness=1.0, combined=None, bootstrap=False):
    metrics = {"raw_score": raw, "correctness": correctness, "eval_time": 1e10}
    if combined is not None:
        metrics["combined_score"] = combined
    return Program(
        id=name,
        code=f"# {name}\npass\n",
        language="python",
        metrics=metrics,
        metadata={"tt_bootstrap": True} if bootstrap else {},
    )


@pytest.mark.parametrize("mode, expected", [("minimize", "fast"), ("maximize", "slow")])
def test_tt_raw_direction_ignores_adversarial_or_missing_combined(mode, expected):
    db = database(mode)
    values = [
        program("fast", 3500, combined=-1e100),
        program("slow", 8000, combined=1e100),
        program("middle", 4500),
        program("error", None, correctness=0, combined=-0.4),
    ]
    for value in values:
        db.add(value)
    assert db.get_best_program().id == expected
    assert db.get_best_program(metric="raw_score").id == expected
    assert db.get_top_programs(10)[0].id == expected
    assert {p.id for p in db.get_top_programs(10)} == {"fast", "slow", "middle"}
    assert len(db.programs) == 4  # Storage is a ledger, not a second search population.
    assert db.feature_map == {}
    assert db.archive == set()


@pytest.mark.parametrize("bad_raw,bad_correctness", [
    (None, 1), (float("nan"), 1), (float("inf"), 1),
    (0.1, 0), (0.1, -1), (0.1, float("nan")), (0.1, float("inf")),
    (0.1, None), (True, 1),
])
def test_all_invalid_returns_no_best_without_metric_average(bad_raw, bad_correctness):
    db = database()
    bad = program("bad", bad_raw, bad_correctness, combined=1e100)
    db.add(bad)
    assert db.get_best_program() is None
    assert db.get_top_programs() == []
    assert db.best_program_id is None
    assert all(value is None for value in db.island_best_programs)


def test_bootstrap_reference_is_not_measured_but_verified_initial_is_eligible():
    db = database()
    db.add(program("bootstrap", 0.001, combined=1e100, bootstrap=True))
    assert db.get_best_program() is None
    measured_initial = program("verified_initial", 0.2316, combined=-0.2316)
    db.add(measured_initial)
    db.add(program("worse_child", 0.3, combined=1 / 0.3))
    assert db.get_best_program().id == "verified_initial"
    assert [p.id for p in db.get_top_programs(5)] == ["verified_initial", "worse_child"]


def test_configure_and_reads_repair_loaded_invalid_cache():
    db = database(None)
    good = program("good", 3500, combined=-3500)
    bad = program("bad", None, 0, combined=-0.4)
    db.programs = {good.id: good, bad.id: bad}
    db.islands[0].update(db.programs)
    db.best_program_id = bad.id
    db.island_best_programs[0] = bad.id
    db.configure_tt_objective("minimize")
    assert db.best_program_id == good.id
    assert db.island_best_programs[0] == good.id
    db.best_program_id = bad.id
    assert db.get_best_program().id == good.id
    good.metrics["correctness"] = 0
    assert db.get_best_program() is None


def test_tt_never_filters_by_combined_or_uses_legacy_map_rankings(monkeypatch):
    db = database()
    monkeypatch.setattr(db, "_calculate_feature_coords", lambda p: pytest.fail("legacy MAP ranking"))
    db.config.quality_filter_enabled = True
    db.config.disable_population_pruning = False
    db.migration_enabled = True
    db.migration_interval = 0
    db.reinit_ratio = 1.0
    for index in range(4):
        db.add_temp(program(str(index), index + 1, combined=(-1) ** index * 1e100))
    stats = db.update_database_from_temp(verbose=False)
    assert stats["added"] == 4
    assert stats["filtered_quality"] == 0
    assert not stats["migration_triggered"]
    assert len(db.programs) == 4
    assert not db.should_reinitialize_database(100)[0]
    assert db._is_better(db.programs["0"], db.programs["1"])
    with pytest.raises(ValueError, match="raw_score"):
        db.get_best_program(metric="combined_score")
    with pytest.raises(ValueError, match="raw_score"):
        db.get_top_programs(metric="combined_score")


def test_generic_database_keeps_legacy_combined_ranking():
    db = database(None)
    db.add(program("good", 3500, combined=-3500))
    db.add(program("legacy_error", None, 0, combined=-0.4))
    assert db.tt_objective_mode is None
    assert db.get_best_program().id == "legacy_error"
    assert db._is_better(db.programs["legacy_error"], db.programs["good"])


def test_recorder_exports_raw_best_and_preserves_stale_files(tmp_path, capsys):
    db = database()
    good = program("good", 3500, combined=-3500)
    db.add(good)
    db.add(program("error", None, 0, combined=-0.4))
    recorder = GymRecorder(SimpleNamespace(database=db), str(tmp_path))
    adapter = SimpleNamespace(database=db)
    recorder._save_best_program_adapted(adapter, 0, save_runtime_env=False)
    best_dir = tmp_path / "best_program/best_step_0"
    assert json.loads((best_dir / "best_metadata_step_0.json").read_text())["id"] == good.id
    recorder.print_database_score_distribution()
    output = capsys.readouterr().out
    assert "1/2 programs" in output
    assert "best raw_score: 3500" in output
    assert "-0.4" not in output

    # A retry cannot leave the former export masquerading as a current best.
    good.metrics["correctness"] = 0
    recorder._save_best_program_adapted(adapter, 0, save_runtime_env=False)
    assert not best_dir.exists()
    preserved = list((tmp_path / "best_program").glob("invalidated_best_step_0_*"))
    assert len(preserved) == 1
    assert (preserved[0] / "best_program_step_0.py").read_text() == good.code
    recorder._save_best_program_adapted(adapter, 1, save_runtime_env=False)
    assert not (tmp_path / "best_program/best_step_1").exists()


@pytest.mark.parametrize("mode,expected", [("minimize", 3500.0), ("maximize", 8000.0)])
def test_tt_island_stats_use_only_eligible_raw_scores(mode, expected):
    db = database(mode)
    values = [
        program("fast", 3500, combined=1e100),
        program("slow", 8000, combined=-1e100),
        program("error", None, correctness=0, combined=-0.4),
        program("incorrect", -1e9, correctness=0, combined=1e100),
        program("bootstrap", 0.1, bootstrap=True),
        program("nonfinite", float("nan")),
    ]
    for value in values:
        db.add(value, target_island=0)
    stats = db.get_island_stats()
    assert stats[0]["population_size"] == len(values)
    assert stats[0]["best_score"] == expected
    assert stats[0]["average_score"] == pytest.approx(5750.0)
    assert stats[1]["best_score"] is None
    assert stats[1]["average_score"] is None


@pytest.mark.parametrize("mode,expected", [("minimize", "fast"), ("maximize", "slow")])
def test_tt_cleanup_recomputes_stale_and_ineligible_island_bests(mode, expected):
    db = database(mode)
    for value in [program("fast", 3500, combined=-1e100),
                  program("slow", 8000, combined=1e100),
                  program("error", None, correctness=0, combined=1e101)]:
        db.add(value, target_island=0)
    db.islands[0].add("deleted")
    for stale in ["deleted", "error", None]:
        db.island_best_programs[0] = stale
        db.island_best_programs[1] = expected  # Existing program in the wrong island.
        db._cleanup_stale_island_bests()
        assert db.island_best_programs == [expected, None]


def test_tt_island_log_handles_no_eligible_programs_without_fabricated_zero(capsys):
    db = database()
    db.add(program("former_best", 3500), target_island=0)
    db.programs["former_best"].metrics["correctness"] = 0
    db.add(program("bootstrap", 3846.0, bootstrap=True), target_island=0)
    db.island_best_programs[0] = "former_best"
    stats = db.get_island_stats()
    assert stats[0]["population_size"] == 2
    assert stats[0]["best_score"] is None
    assert stats[0]["average_score"] is None
    db.log_island_status()
    output = capsys.readouterr().out
    assert "TT raw_score, minimize" in output
    assert output.count("best=n/a, avg=n/a") == 2
    assert "best=0.0000" not in output
    assert "former_b" not in output
    assert db.island_best_programs == [None, None]


def test_tt_island_log_matches_raw_direction_and_repaired_best_id(capsys):
    db = database()
    db.add(program("fast", 3500, combined=-1e100), target_island=0)
    db.add(program("slow", 8000, combined=1e100), target_island=0)
    db.island_best_programs[0] = "slow"
    db.log_island_status()
    output = capsys.readouterr().out
    assert "best=3500.0000, avg=5750.0000" in output
    assert "(best: fast...)" in output
    assert "(best: slow...)" not in output


def test_generic_island_stats_cleanup_and_log_keep_legacy_behavior(capsys):
    db = database(None)
    good = program("good", 3500, combined=-3500)
    error = program("error", None, correctness=0, combined=-0.4)
    db.programs = {good.id: good, error.id: error}
    db.islands[0] = {good.id, error.id}
    db.island_best_programs[0] = "deleted"
    db._cleanup_stale_island_bests()
    assert db.island_best_programs[0] == error.id
    stats = db.get_island_stats()
    assert stats[0]["best_score"] == -0.4
    assert stats[0]["average_score"] == pytest.approx(-1750.2)
    assert stats[1]["best_score"] == 0.0
    assert stats[1]["average_score"] == 0.0
    db.log_island_status()
    output = capsys.readouterr().out
    assert output.startswith("Island Status:\n")
    assert "best=-0.4000, avg=-1750.2000" in output
    assert "best=0.0000, avg=0.0000" in output


@pytest.mark.parametrize("empty_island", [False, True])
def test_tt_top_programs_rejects_legacy_metric_even_without_candidates(empty_island):
    db = database()
    if empty_island:
        db.add(program("valid", 3500), target_island=0)
    with pytest.raises(ValueError, match="raw_score"):
        db.get_top_programs(metric="combined_score", island_idx=1 if empty_island else None)
    assert db.get_top_programs(island_idx=1 if empty_island else None) == []
    generic = database(None)
    assert generic.get_top_programs(metric="combined_score") == []


def test_small_artifacts_roundtrip_bytes_and_literal_markers_through_save(tmp_path, monkeypatch):
    monkeypatch.setenv("ENABLE_ARTIFACTS", "true")
    db = database(None)
    value = program("artifacts", 1, combined=1)
    db.add(value)
    artifacts = {
        "binary": b"\x00\xff\x80hello",
        "empty": b"",
        "text": "aGVsbG8=",
        "marker_with_extra_key": {"__bytes__": "aGVsbG8=", "note": "keep"},
        "literal_marker": {"__bytes__": "aGVsbG8="},
        "literal_escape": {"__artifact_dict__": {"__bytes__": "aGVsbG8="}},
        "nested": {"values": [b"nested", {"__bytes__": "aGVsbG8="}]},
        "__bytes__": "aGVsbG8=",  # Artifact names are never interpreted as markers.
    }
    db.store_artifacts(value.id, artifacts)
    assert db.get_artifacts(value.id) == artifacts
    assert value.artifact_dir is None
    db.save(str(tmp_path / "saved"))
    restored = database(None)
    restored.load(str(tmp_path / "saved"))
    assert restored.get_artifacts(value.id) == artifacts


@pytest.mark.parametrize("stored,expected", [
    ({"__bytes__": "aGVsbG8="}, b"hello"),
    ({"__bytes__": ""}, b""),
    ({"__bytes__": "aGVsbG8=", "note": "keep"}, {"__bytes__": "aGVsbG8=", "note": "keep"}),
    ({"__bytes__": "not base64!"}, {"__bytes__": "not base64!"}),
    ({"__bytes__": "中文"}, {"__bytes__": "中文"}),
    ({"__bytes__": "Zh=="}, {"__bytes__": "Zh=="}),  # Noncanonical padding bits.
    ({"__bytes__": 12}, {"__bytes__": 12}),
    ({"__artifact_dict__": {"note": "keep"}}, {"__artifact_dict__": {"note": "keep"}}),
    ({"__artifact_dict__": {"__artifact_dict__": {"user": "keep"}}},
     {"__artifact_dict__": {"__artifact_dict__": {"user": "keep"}}}),
    ({"nested": [{"__bytes__": "aGVsbG8="}]}, {"nested": [b"hello"]}),
])
def test_legacy_small_artifacts_decode_only_exact_valid_bytes_markers(stored, expected):
    db = database(None)
    value = program("historical", 1, combined=1)
    value.artifacts_json = json.dumps({"payload": stored, "__bytes__": "aGVsbG8="})
    db.add(value)
    assert db.get_artifacts(value.id) == {"payload": expected, "__bytes__": "aGVsbG8="}


@pytest.mark.parametrize("literal_marker", [False, True])
def test_artifact_prompts_remain_readable_by_gym_recorder(tmp_path, monkeypatch, literal_marker):
    monkeypatch.setenv("ENABLE_ARTIFACTS", "true")
    db = database(None)
    value = program("prompts", 1, combined=1)
    db.add(value)
    prompts = {"evolution": {"system": "system text", "user": "user text", "responses": ["answer"]}}
    artifacts = {"prompts": prompts, "binary": b"\xff"}
    if literal_marker:
        artifacts["literal_marker"] = {"__bytes__": "aGVsbG8="}
    db.store_artifacts(value.id, artifacts)
    assert db.get_artifacts(value.id) == artifacts
    if not literal_marker:
        assert json.loads(value.artifacts_json)["prompts"] == prompts
    recorder = GymRecorder(SimpleNamespace(database=db), str(tmp_path))
    recorder._extract_prompts_for_record(value, str(tmp_path), training_step=0)
    extracted = tmp_path / "extracted_prompts" / value.id / "evolution"
    assert (extracted / "system.txt").read_text().endswith("system text\n")
    assert (extracted / "user.txt").read_text().endswith("user text\n")
    assert (extracted / "responses_1.txt").read_text().endswith("answer\n")
