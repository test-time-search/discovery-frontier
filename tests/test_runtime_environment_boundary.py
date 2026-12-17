"""Exercise the real parent-side collection and persistence boundaries."""
from pathlib import Path
from types import SimpleNamespace
import asyncio
import os
import shutil
import stat
import tempfile

import pytest

from openevolve.config import EvaluatorConfig
from openevolve.controller import OpenEvolve
from openevolve.evaluator import Evaluator
from openevolve.evolving_gym.gym_recorder import GymRecorder
from openevolve.utils import runtime_files


def evaluator_for_collection():
    evaluator = object.__new__(Evaluator)
    evaluator.config = EvaluatorConfig(
        collect_runtime_environments=True, runtime_environment_patterns=["*"],
    )
    evaluator._pending_runtime_environments = {}
    return evaluator


def source_tree(tmp_path):
    source = tmp_path / "candidate"
    source.mkdir()
    host = tmp_path / "host-only"
    host.mkdir()
    canary = host / "canary.txt"
    canary.write_bytes(b"private-test-canary")
    (source / "file-link").symlink_to(canary)
    (source / "directory-link").symlink_to(host, target_is_directory=True)
    data = source / "results"
    data.mkdir()
    (data / "empty").mkdir()
    (data / "search_info.json").write_bytes(b'{"current_solution":{"data":[1,1]}}')
    (data / ".kept").write_bytes(b"nested hidden file")
    (data / "nested-link").symlink_to(host, target_is_directory=True)
    (source / ".not-selected").write_bytes(b"top-level hidden file")
    return source, canary


def assert_clean_tree(path):
    assert (path / "results/search_info.json").read_bytes() == b'{"current_solution":{"data":[1,1]}}'
    assert (path / "results/.kept").read_bytes() == b"nested hidden file"
    assert (path / "results/empty").is_dir()
    assert not (path / ".not-selected").exists()
    for name in ("file-link", "directory-link", "results/nested-link"):
        assert not os.path.lexists(path / name)


def test_collect_and_both_savers_keep_data_without_following_links(tmp_path):
    source, canary = source_tree(tmp_path)
    evaluator = evaluator_for_collection()
    try:
        evaluator._collect_runtime_environment(str(source), "bounded-files")
        collected = Path(evaluator.get_pending_runtime_environment("bounded-files"))
        assert_clean_tree(collected)

        # Restored/external pending artifacts also pass through the saver boundary.
        (collected / "restored-link").symlink_to(canary)
        recorder = object.__new__(GymRecorder)
        recorder._save_runtime_environment(
            SimpleNamespace(evaluator=evaluator), "bounded-files", str(tmp_path / "best"), is_best=True,
        )
        controller = object.__new__(OpenEvolve)
        controller.evaluator = evaluator
        controller._save_runtime_environment(str(tmp_path / "checkpoint"), "bounded-files")
        for target in (tmp_path / "best/runtime_environment", tmp_path / "checkpoint/runtime_environment"):
            assert_clean_tree(target)
            assert not os.path.lexists(target / "restored-link")
        assert canary.read_bytes() == b"private-test-canary"
    finally:
        for directory in evaluator._pending_runtime_environments.values():
            shutil.rmtree(directory)


@pytest.mark.parametrize("pattern", ["files/*", "**/*.json"])
def test_glob_does_not_traverse_linked_directories(tmp_path, monkeypatch, pattern):
    source = tmp_path / "source"
    source.mkdir()
    host = tmp_path / "host"
    host.mkdir()
    (host / "host.json").write_bytes(b"host-only")
    (source / "files").mkdir()
    (source / "files/ok.json").write_bytes(b"{}")
    (source / "files/outside").symlink_to(host, target_is_directory=True)
    (source / "outside").symlink_to(host, target_is_directory=True)
    scanned_host = False
    real_scandir = os.scandir

    def checked_scandir(path):
        nonlocal scanned_host
        actual = Path(os.readlink(f"/proc/self/fd/{path}")) if isinstance(path, int) else Path(path)
        if actual == host:
            scanned_host = True
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", checked_scandir)
    destination = tmp_path / "saved"
    runtime_files.copy_runtime_files(source, destination, [pattern])
    assert (destination / "files/ok.json").read_bytes() == b"{}"
    assert not scanned_host
    assert not any(p.name == "host.json" for p in destination.rglob("*"))


def test_regular_files_preserve_bytes_mode_and_time_special_files_are_skipped(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    data = source / "program.py"
    data.write_bytes(b"print('ok')\n")
    data.chmod(0o751)
    os.utime(data, ns=(1_700_000_000_000_000_000,) * 2)
    os.mkfifo(source / "pipe")
    host = tmp_path / "host-file"
    host.write_bytes(b"host")
    os.link(host, source / "hard-link")
    destination = tmp_path / "saved"
    assert runtime_files.copy_runtime_files(source, destination) == 1
    copied = destination / "program.py"
    assert copied.read_bytes() == data.read_bytes()
    assert stat.S_IMODE(copied.stat().st_mode) == 0o751
    assert copied.stat().st_mtime_ns == data.stat().st_mtime_ns
    assert not os.path.lexists(destination / "pipe")
    assert not os.path.lexists(destination / "hard-link")


def test_destination_links_cannot_overwrite_host_content(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "leaf").write_bytes(b"new artifact")
    (source / "directory").mkdir()
    (source / "directory/leaf").write_bytes(b"nested artifact")
    host = tmp_path / "host"
    host.mkdir()
    (host / "leaf").write_bytes(b"keep host")
    destination = tmp_path / "saved"
    destination.mkdir()
    (destination / "leaf").symlink_to(host / "leaf")
    (destination / "directory").symlink_to(host, target_is_directory=True)
    try:
        runtime_files.copy_runtime_files(source, destination)
    except OSError:
        pass  # Refusing the destination directory link is also acceptable.
    assert (host / "leaf").read_bytes() == b"keep host"


def test_file_replaced_with_link_before_open_is_never_read(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    candidate_file = source / "race.txt"
    candidate_file.write_bytes(b"candidate")
    host = tmp_path / "host"
    host.write_bytes(b"host-only")
    original_open = os.open
    replaced = False

    def swap_before_open(path, flags, *args, **kwargs):
        nonlocal replaced
        if path == "race.txt" and kwargs.get("dir_fd") is not None and not replaced:
            replaced = True
            candidate_file.unlink()
            candidate_file.symlink_to(host)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_before_open)
    destination = tmp_path / "saved"
    runtime_files.copy_runtime_files(source, destination)
    assert replaced
    assert not (destination / "race.txt").exists()


def test_linked_source_root_is_rejected(tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    (host / "canary").write_bytes(b"private")
    alias = tmp_path / "source"
    alias.symlink_to(host, target_is_directory=True)
    destination = tmp_path / "saved"
    try:
        runtime_files.copy_runtime_files(alias, destination)
    except OSError:
        pass
    assert not (destination / "canary").exists()


def test_evaluation_collects_and_cleans_up_under_symlinked_tmpdir(tmp_path, monkeypatch):
    actual_tmp = tmp_path / "actual-tmp"
    actual_tmp.mkdir()
    tmp_alias = tmp_path / "tmp-alias"
    tmp_alias.symlink_to(actual_tmp, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(tmp_alias))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert tempfile.gettempdir() == str(tmp_alias)

    canary = tmp_path / "host-only"
    canary.write_bytes(b"keep host content")
    evaluation_file = tmp_path / "evaluation.py"
    evaluation_file.write_text(
        "from pathlib import Path\n"
        "def evaluate(program_path):\n"
        "    work = Path(program_path).parent\n"
        "    (work / 'search_info.json').write_bytes(b'{\"data\": [1, 1]}')\n"
        "    (work / 'work-path.txt').write_text(str(work))\n"
        "    (work / 'host-link').symlink_to(Path(__file__).with_name('host-only'))\n"
        "    return {'raw_score': 2.0, 'combined_score': 0.5}\n"
    )
    evaluator = Evaluator(
        EvaluatorConfig(timeout=2, max_retries=0, cascade_evaluation=False,
                        collect_runtime_environments=True, runtime_environment_patterns=["*"]),
        str(evaluation_file),
    )
    try:
        async def exercise():
            # Keep the restricted test runtime's selector awake for executor completion.
            async def timer():
                for _ in range(10):
                    await asyncio.sleep(0.01)
            result, _ = await asyncio.gather(evaluator.evaluate_program("pass\n", "tmp-alias"), timer())
            return result

        assert asyncio.run(exercise()) == {"raw_score": 2.0, "combined_score": 0.5}
        pending = evaluator.get_pending_runtime_environment("tmp-alias")
        assert pending is not None
        collected = Path(pending)
        assert collected.parent == actual_tmp
        assert (collected / "search_info.json").read_bytes() == b'{"data": [1, 1]}'
        assert (collected / "program.py").read_text() == "pass\n"
        work = Path((collected / "work-path.txt").read_text())
        assert work.parent == actual_tmp
        assert not work.exists()
        assert not os.path.lexists(collected / "host-link")
        assert canary.read_bytes() == b"keep host content"
    finally:
        evaluator.shutdown(wait=True)
    assert not list(actual_tmp.iterdir())
