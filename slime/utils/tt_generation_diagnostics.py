"""Opt-in, per-request generation evidence; never part of sampling decisions."""

import gzip
import json
import os
import tempfile
import uuid
from pathlib import Path


class GenerationPhaseDiagnostic:
    """Save the backend response before parsing, then enrich the same artifact.

    Each invocation owns a unique gzip JSON file. Atomic replacement keeps a
    readable raw snapshot even if later parsing or response extraction fails.
    Prompt IDs and sampling parameters are saved only on explicit request.
    """

    def __init__(self, directory, *, sample, payload, output, phase, evaluation, renderer_style,
                 started_at_unix_s=None, response_received_at_unix_s=None, persist_input_ids=False):
        self.path = Path(directory) / f"{phase}_{uuid.uuid4().hex}.json.gz"
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        context = metadata.get("tt_context")
        context = dict(context) if isinstance(context, dict) else {}
        audit = metadata.get("tt_batch_audit")
        if isinstance(audit, dict):
            context.update(audit)
        raw = output if isinstance(output, dict) else {}
        meta = raw.get("meta_info")
        meta = meta if isinstance(meta, dict) else {}
        token_ids = []
        parse_error = None
        try:
            token_ids = [entry[1] for entry in meta.get("output_token_logprobs", [])]
        except (TypeError, IndexError, KeyError) as exc:
            parse_error = {"type": type(exc).__name__, "message": str(exc)}
        sampling = payload["sampling_params"]
        self.record = {
            "schema_version": "tt_generation_diagnostics_v1",
            "phase": phase,
            "evaluation": evaluation,
            "renderer_style": renderer_style,
            "sample": {
                "index": sample.index,
                "group_index": sample.group_index,
                "session_id": sample.session_id,
                "rollout_id": context.get("rollout_id", metadata.get("start_rollout_id")),
                "child_attempt_id": context.get("child_attempt_id"),
                "audit_attempt_uuid": context.get("audit_attempt_uuid"),
            },
            "request": {
                "started_at_unix_s": started_at_unix_s,
                "input_token_count": len(payload["input_ids"]),
                "max_new_tokens": sampling.get("max_new_tokens"),
                "stop": sampling.get("stop"),
                "stop_token_ids": sampling.get("stop_token_ids"),
                "no_stop_trim": sampling.get("no_stop_trim"),
            },
            "raw": {
                "response_received_at_unix_s": response_received_at_unix_s,
                "text": raw.get("text"),
                "text_present": "text" in raw,
                "output_ids": raw.get("output_ids"),
                "output_ids_present": "output_ids" in raw,
                "logprob_token_ids": token_ids,
                "logprob_token_ids_parse_error": parse_error,
                "output_token_logprobs_present": "output_token_logprobs" in meta,
                "completion_tokens": meta.get("completion_tokens"),
                "finish_reason": meta.get("finish_reason"),
                "prompt_tokens": meta.get("prompt_tokens"),
                "cached_tokens": meta.get("cached_tokens"),
                "num_retractions": meta.get("num_retractions"),
                "weight_version": meta.get("weight_version"),
                "unexpected_response": output if not isinstance(output, dict) else None,
            },
            "processing_status": "raw_received",
        }
        if persist_input_ids:
            self.record["request"]["input_token_ids"] = list(payload["input_ids"])
            self.record["request"]["sampling_params"] = dict(sampling)
        # This must precede the rollout parser and any tokenizer/extraction call.
        self._write()

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1, mtime=0) as compressed:
                    compressed.write(json.dumps(self.record, ensure_ascii=False, allow_nan=False).encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def parsed(self, sample, tokens, **boundaries):
        raw = self.record["raw"]
        self.record["processing_status"] = "phase_processed"
        self.record["processed"] = {
            "cumulative_response_before_renderer": sample.response,
            "cumulative_response_token_count": sample.response_length,
            "sample_status": sample.status.value,
            "parsed_token_count": len(tokens),
            "completion_count_matches_parsed": (
                raw["completion_tokens"] == len(tokens) if raw["completion_tokens"] is not None else None
            ),
            "output_ids_match_parsed": raw["output_ids"] == tokens if raw["output_ids_present"] else None,
            **boundaries,
        }
        self._write()

    def parsing_failed(self, error):
        self.record["processing_status"] = "parsing_failed"
        self.record["processing_error"] = {"type": type(error).__name__, "message": str(error)}
        self._write()

    def finalized(self, sample, *, renderer_applied):
        self.record["processing_status"] = "complete"
        self.record["final"] = {
            "response": sample.response,
            "response_token_count": sample.response_length,
            "sample_status": sample.status.value,
            "renderer_applied": renderer_applied,
            "two_phase": (sample.metadata or {}).get("tt_two_phase"),
        }
        self._write()
