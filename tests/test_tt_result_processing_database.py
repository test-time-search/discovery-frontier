"""Batch ledger checks stay bounded without losing deletion detection."""

import pytest

from test_tt_raw_score_database import database, program


def test_temp_merge_validates_at_boundaries_and_matches_individual_adds(monkeypatch):
    merged, individual = database(), database()
    calls = []
    validate = merged._assert_ledger_only_programs_monotonic

    def counted(operation):
        calls.append(operation)
        return validate(operation)

    monkeypatch.setattr(merged, "_assert_ledger_only_programs_monotonic", counted)
    for index in range(512):
        # Repeated IDs must preserve their existing overwrite semantics.
        name = str(index % 500)
        merged.add_temp(program(name, index))
        individual.add(program(name, index))
    result = merged.update_database_from_temp(verbose=False)
    assert result["added"] == 512
    assert len(calls) == 2
    assert list(merged.programs) == list(individual.programs)
    assert {key: row.metrics for key, row in merged.programs.items()} == {
        key: row.metrics for key, row in individual.programs.items()
    }
    assert merged.best_program_id == individual.best_program_id
    assert merged._ledger_only_program_ids == set(merged.programs)
    assert merged._ledger_only_last_program_count == len(merged.programs)


def test_individual_add_still_detects_hidden_deletion_with_unchanged_count():
    db = database()
    db.add(program("old", 1))
    del db.programs["old"]
    db.programs["untracked"] = program("untracked", 2)
    with pytest.raises(RuntimeError, match="missing program ids.*old"):
        db.add(program("new", 3))


def test_merge_detects_deletion_before_later_reinsertion(monkeypatch):
    db = database()
    db.add_temp(program("new", 1))
    db.add_temp(program("new", 2))

    def delete_new():
        del db.programs["new"]

    monkeypatch.setattr(db, "increment_island_generation", delete_new)
    with pytest.raises(RuntimeError, match="missing program ids.*new"):
        db.update_database_from_temp(verbose=False)
    assert "new" not in db.programs


def test_merge_detects_reinsertion_after_equal_count_replacement(monkeypatch):
    db = database()
    db.add(program("old", 1))
    db.add_temp(program("new", 2))
    db.add_temp(program("old", 3))
    update_best = db._update_best_program

    def replace_old(added):
        update_best(added)
        if added.id == "new":
            del db.programs["old"]
            db.programs["untracked"] = program("untracked", 4)

    monkeypatch.setattr(db, "_update_best_program", replace_old)
    with pytest.raises(RuntimeError, match="missing program ids.*old"):
        db.update_database_from_temp(verbose=False)
    assert "old" not in db.programs


@pytest.mark.parametrize("raise_after_delete", [False, True])
def test_merge_boundary_detects_equal_count_replacement_even_after_error(
    monkeypatch, raise_after_delete,
):
    db = database()
    db.add(program("old", 1))
    db.add_temp(program("new", 2))

    def replace_old(_program):
        del db.programs["old"]
        db.programs["untracked"] = program("untracked", 3)
        if raise_after_delete:
            raise ValueError("later update failed")

    monkeypatch.setattr(db, "_update_best_program", replace_old)
    with pytest.raises(RuntimeError, match="missing program ids.*old"):
        db.update_database_from_temp(verbose=False)


def test_merge_tracks_new_id_when_its_update_deletes_it_and_raises(monkeypatch):
    db = database()
    db.add_temp(program("new", 1))

    def fail_after_delete(added):
        del db.programs[added.id]
        raise ValueError("update failed")

    monkeypatch.setattr(db, "_update_best_program", fail_after_delete)
    with pytest.raises(RuntimeError, match="missing program ids.*new"):
        db.update_database_from_temp(verbose=False)


def test_merge_preserves_original_failure_when_ledger_is_intact(monkeypatch):
    db = database()
    db.add_temp(program("new", 1))

    def fail(_program):
        raise ValueError("update failed")

    monkeypatch.setattr(db, "_update_best_program", fail)
    with pytest.raises(ValueError, match="update failed"):
        db.update_database_from_temp(verbose=False)
    monkeypatch.undo()
    db.add(program("next", 2))
    assert set(db.programs) == {"new", "next"}
