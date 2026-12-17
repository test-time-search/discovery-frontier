import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'openevolve_adapted'))
from openevolve.modular_utils.execution_backend import create_execution_backend
from openevolve.modular_utils.slurm_bwrap_backend import SlurmBwrapExecutionBackendConfig
from openevolve.modular_utils.resource_containment import ResourceContainmentFatal


def settings():
    return dict(python_executable='/usr/bin/python3', runtime_roots=[], step_cpus=1,
                logical_cpus=2, memory_mb=2048)


@pytest.mark.parametrize('key', ['step_cpus','logical_cpus'])
@pytest.mark.parametrize('bad', [None, 0, -1, True, 1.5, '2'])
def test_resources_require_explicit_positive_integers(key, bad):
    data=settings(); data[key]=bad
    with pytest.raises(ValueError):
        SlurmBwrapExecutionBackendConfig.from_dict(data)


@pytest.mark.parametrize('bad', [None, -1, True, 1.5, '0'])
def test_memory_requires_explicit_nonnegative_integer(bad):
    data = settings(); data['memory_mb'] = bad
    with pytest.raises(ValueError):
        SlurmBwrapExecutionBackendConfig.from_dict(data)


def test_explicit_zero_memory_shares_allocation_without_changing_other_limits():
    data = settings(); data.update(memory_mb=0, max_tree_rss_mb=8192)
    cfg = SlurmBwrapExecutionBackendConfig.from_dict(data)
    assert cfg.memory_mb == 0
    assert cfg.max_tree_rss_mb == 8192
    assert cfg.logical_cpus == 2 and cfg.step_cpus == 1


@pytest.mark.parametrize('key', ['max_tasks','max_tree_rss_mb','max_result_bytes','workdir_max_entries'])
def test_no_invalid_resource_limits(key):
    data=settings(); data[key]=False
    with pytest.raises(ValueError):
        SlurmBwrapExecutionBackendConfig.from_dict(data)


def test_offline_validation_preserves_remote_environment_variables(monkeypatch):
    monkeypatch.delenv('DENOISING_PYTHON', raising=False)
    data=settings(); data['python_executable']='$DENOISING_PYTHON'
    cfg=SlurmBwrapExecutionBackendConfig.from_dict(data, resolve_paths=False)
    assert cfg.python_executable=='$DENOISING_PYTHON'
    with pytest.raises(ValueError, match='Unresolved'):
        SlurmBwrapExecutionBackendConfig.from_dict(data)


def test_no_hidden_process_count_or_pool_policy():
    cfg=SlurmBwrapExecutionBackendConfig.from_dict(settings())
    assert cfg.max_tasks is None and cfg.max_tree_rss_mb is None
    assert 'resource_policy' not in dataclasses.asdict(cfg)


def test_missing_allocation_is_infrastructure_failure(monkeypatch, tmp_path):
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    backend=create_execution_backend({'type':'slurm_bwrap','slurm_bwrap':settings()})
    program=tmp_path/'program.py'; program.write_text("print('must not run')")
    with pytest.raises(ResourceContainmentFatal, match='no fallback'):
        backend.run_program(str(program),str(tmp_path),10)


def test_unknown_fields_are_not_silently_ignored():
    data=settings(); data['memmory_mb']=1024
    with pytest.raises(ValueError,match='Unknown'):
        SlurmBwrapExecutionBackendConfig.from_dict(data)


def test_step_closure_uses_kernel_descendant_population(tmp_path):
    from openevolve.modular_utils.slurm_bwrap_backend import _step_empty
    events=tmp_path/'cgroup.events'
    events.write_text('populated 1\nfrozen 0\n')
    assert not _step_empty(str(tmp_path))
    events.write_text('populated 0\nfrozen 0\n')
    assert _step_empty(str(tmp_path))
    events.unlink()
    assert _step_empty(str(tmp_path/'removed-step'))


def test_deactivating_cgroup_is_retried_not_assumed_empty(monkeypatch, tmp_path):
    import errno
    from openevolve.modular_utils.slurm_bwrap_backend import _step_empty
    original=Path.open
    def unavailable(path, *args, **kwargs):
        if path.name=='cgroup.events':
            raise OSError(errno.ENODEV, 'deactivating cgroup')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'open',unavailable)
    assert not _step_empty(str(tmp_path))


def test_permission_failure_is_not_closure_proof(monkeypatch, tmp_path):
    from openevolve.modular_utils.slurm_bwrap_backend import _step_empty
    def denied(*args,**kwargs):
        raise PermissionError('cannot inspect cgroup')
    monkeypatch.setattr(Path,'open',denied)
    with pytest.raises(PermissionError):
        _step_empty(str(tmp_path))


def test_kernel_memory_peak_is_distinct_from_rss_and_unavailable_is_not_zero(tmp_path):
    from openevolve.modular_utils.slurm_bwrap_runner import memory_peak

    missing = memory_peak(tmp_path)
    assert missing['memory_peak_bytes'] is None
    assert 'memory_peak_unavailable' in missing
    (tmp_path / 'memory.peak').write_text('314572800\n')
    assert memory_peak(tmp_path) == {'memory_peak_bytes': 314572800}
    (tmp_path / 'memory.peak').write_text('max\n')
    malformed = memory_peak(tmp_path)
    assert malformed['memory_peak_bytes'] is None
    assert 'invalid memory.peak' in malformed['memory_peak_unavailable']
