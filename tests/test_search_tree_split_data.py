import base64
import gzip
import json
import re
from pathlib import Path

import pytest

from tests.test_tt_execution_evidence_adapter import _canonical_dft_v2_fixture
from tools.tt_canonical_selector import search_tree
from tools.tt_canonical_selector.common import CanonicalSelectorError


def _read_static_resource(path: Path):
    script = path.read_text(encoding="utf-8")
    encoded = re.fullmatch(r'document\.currentScript\.treeData="([^"]+)";\s*', script)
    assert encoded is not None, path
    return json.loads(gzip.decompress(base64.b64decode(encoded[1], validate=True)))


def test_split_export_restores_details_and_detects_corrupt_resources(tmp_path):
    source = _canonical_dft_v2_fixture(tmp_path / "attempt")
    output = tmp_path / "view"
    search_tree.main([
        "build", "--run", f"example={source}", "--out-dir", str(output),
        "--through-rollout", "0", "--no-plots", "--split-data",
    ])
    (original,) = search_tree.load_bundle(output)["runs"]

    html = (output / "index.html").read_text(encoding="utf-8")
    start = re.search(r'<script id="search-tree-bundle" type="application/json">(.*?)</script>', html, re.S)
    assert start is not None
    entry = json.loads(start[1])
    assert "runs" not in entry
    assert '<script id="search-tree-detail-' not in html

    (run,) = _read_static_resource(output / entry["structure"])["runs"]
    assert run["coverage"] == original["coverage"]
    assert len(run["nodes"]) == len(original["nodes"])
    assert "offspring" not in run
    assert all("state_fact" not in node for node in run["nodes"])

    node_facts = {}
    for parts in run["_web_parts"].values():
        if "nodes" in parts:
            for state_id, detail in _read_static_resource(output / parts["nodes"]).items():
                if "state_fact" in detail:
                    node_facts[state_id] = detail["state_fact"]
    assert node_facts == {
        node["state_id"]: node["state_fact"] for node in original["nodes"] if "state_fact" in node
    }

    pages = [output / name for name in run["_web_parts"]["0"]["offspring"]]
    assert [row for page in pages for row in _read_static_resource(page)] == original["offspring"]
    pages[0].write_bytes(b"corrupt page")
    with pytest.raises(CanonicalSelectorError, match="integrity failure"):
        search_tree.load_bundle(output)
