from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

from slime.utils import rollout_load_evidence
from slime.utils.rollout_load_evidence import capture


def test_capture_preserves_actual_load_and_metric_labels_without_secrets():
    def get(url, *, timeout):
        assert timeout == 2
        payload = ({"server_args": {"api_key": "secret", "tp_size": 2, "mem_fraction_static": 0.85,
                                   "mamba_full_memory_ratio": 0.3}}
                   if url.endswith("server_info") else [{"running_requests": 73, "waiting_requests": 4}])
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload,
                               text='# HELP ignored\nsglang:num_requests_total{worker="0"} 73\nprocess_threads 5')
    row = capture(SimpleNamespace(get=get), {"url": "http://engine", "rank": 2}, include_server_info=True)
    assert row["v1/loads"][0]["running_requests"] == 73
    assert row["metrics"] == ['sglang:num_requests_total{worker="0"} 73']
    assert row["server_info"] == {"tp_size": 2, "mem_fraction_static": 0.85, "mamba_full_memory_ratio": 0.3}
    assert "secret" not in str(row)


def test_missing_telemetry_is_not_zero_load():
    def fail(*args, **kwargs):
        raise TimeoutError("endpoint unavailable")
    row = capture(SimpleNamespace(get=fail), {"url": "http://engine", "rank": 2})
    assert "error" in row["v1/loads"] and "error" in row["metrics"]


def test_monitor_waits_ten_seconds_between_capture_rounds(tmp_path, monkeypatch):
    class RecordingStop:
        def __init__(self):
            self.waits = []

        def is_set(self):
            return len(self.waits) == 2

        def wait(self, timeout):
            self.waits.append(timeout)
            return self.is_set()

    session = SimpleNamespace(trust_env=True)
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(Session=lambda: nullcontext(session)))
    captured = []

    def fake_capture(actual_session, endpoint, *, include_server_info=False):
        assert actual_session is session
        captured.append(include_server_info)
        return {"engine": endpoint, "include_server_info": include_server_info}

    monkeypatch.setattr(rollout_load_evidence, "capture", fake_capture)
    endpoint = {"url": "http://engine", "rank": 0}
    monitor = rollout_load_evidence.RolloutLoadEvidence(tmp_path, [endpoint])
    monitor._stop = RecordingStop()
    monitor._run()

    assert monitor.error is None
    assert monitor._stop.waits == [10, 10]
    assert captured == [True, False]
    assert session.trust_env is False
    rows = [json.loads(line) for line in (tmp_path / "engine_loads.jsonl").read_text().splitlines()]
    assert rows == [{"engine": endpoint, "include_server_info": first} for first in (True, False)]
