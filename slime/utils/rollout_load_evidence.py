"""Read-only per-engine telemetry for the opt-in Bridge migration acceptance."""

import json
from pathlib import Path
import threading
import time


SERVER_FIELDS = {"model_path", "tp_size", "context_length", "mem_fraction_static",
                 "mamba_full_memory_ratio", "max_running_requests", "max_total_tokens", "enable_metrics"}


def capture(session, endpoint, *, include_server_info=False):
    row = {"time": time.time(), "engine": endpoint}
    paths = ["v1/loads", "metrics"]
    if include_server_info:
        paths.append("server_info")
    for path in paths:
        try:
            response = session.get(f"{endpoint['url']}/{path}", timeout=2)
            response.raise_for_status()
            if path == "metrics":
                row[path] = [line for line in response.text.splitlines()
                             if line.startswith(("sglang:", "sglang_"))]
            elif path == "server_info":
                payload = response.json()
                args = payload.get("server_args", payload)
                row[path] = {key: args[key] for key in SERVER_FIELDS if key in args}
            else:
                row[path] = response.json()
        except Exception as exc:
            # An unavailable endpoint is missing evidence, never a zero value.
            row[path] = {"error": f"{type(exc).__name__}: {exc}"}
    return row


class RolloutLoadEvidence:
    def __init__(self, root, endpoints):
        self.root = Path(root)
        self.endpoints = endpoints
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rollout-load-evidence", daemon=True)
        self.error = None

    def start(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self._thread.start()

    def _run(self):
        import requests

        try:
            with requests.Session() as session, (self.root / "engine_loads.jsonl").open("a", encoding="utf-8") as stream:
                session.trust_env = False  # These are this job's internal HTTP endpoints.
                first = True
                while not self._stop.is_set():
                    for endpoint in self.endpoints:
                        if self._stop.is_set():
                            break
                        row = capture(session, endpoint, include_server_info=first)
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
                        stream.flush()
                    first = False
                    self._stop.wait(10)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)
        if self._thread.is_alive() or self.error:
            raise RuntimeError(f"rollout load evidence failed to close: {self.error}")
