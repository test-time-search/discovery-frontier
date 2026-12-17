from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

import pytest

from tools.tt_canonical_selector.search_tree_html import write_html


def _row(name='qwen3_8b_catalog_repA', *, task='erdos_min_overlap', method='DFT', replicate='repA', model_id='qwen3_8b'):
    return {'run_name': name, 'task_id': task, 'model_id': model_id, 'method': method,
            'replicate': replicate, 'completed_rollouts': 1, 'best_rollout_id': 0,
            'best_raw_score': 0.0, 'protocol_id': None}


def _catalog(row=None):
    row = row or _row()
    model = {"id": row["model_id"], "label": "Qwen3-8B"}
    return {"schema_version": "search_tree_viewer_catalog_v1", "models": [model],
            "current_model_id": row["model_id"], "current_run_id": row["run_name"],
            "task_id": row["task_id"], "runs": [{
                "run_id": row["run_name"], "model_id": model["id"], "model_label": model["label"],
                "task_id": row["task_id"], "task_label": row["task_id"],
                "method": row["method"], "replicate": row["replicate"],
                "label": row["method"], "href": "../example/index.html"}]}


def _embedded(document, element_id):
    match = re.search(r'<script id="' + re.escape(element_id) + r'" type="application/json">(.*?)</script>', document, re.S)
    assert match is not None
    return json.loads(match[1])


def test_catalog_embedding_escapes_labels_and_keeps_bundle_unchanged(tmp_path):
    row = _row(task='ahc058_scheduling')
    catalog = _catalog(row)
    catalog['runs'][0]['label'] = '</script><img src=x onerror=alert(1)>&\u2028\u2029 __PAYLOAD__'
    # Dashboard aliases intentionally differ from the evidence task identity.
    bundle = {'schema_version': 'search_tree_view_v1', 'runs': [
        {'run_id': row['run_name'], 'task': {'task_id': 'ahc058'}, 'nodes': []}]}
    before = deepcopy(bundle)
    page = tmp_path/'index.html'
    write_html(bundle, page, viewer_catalog=catalog)
    document = page.read_text()
    assert _embedded(document, 'search-tree-viewer-catalog') == catalog
    embedded = _embedded(document, 'search-tree-bundle')
    assert embedded['runs'][0].pop('_score_display')['scale'] == 150
    assert embedded == bundle
    assert '<img' not in document
    assert '<label>Model<select id="model-select">' in document
    assert document.index('id="model-select"') < document.index('id="experiment-select"')
    assert '<label>Experiment<select id="experiment-select">' in document
    assert '<label>Run<select id="run-select">' in document
    assert 'id="method-select"' not in document
    assert 'id="rep-select"' not in document
    assert bundle == before


@pytest.mark.parametrize('href', ['https://example.org/x', '//example.org/x', 'javascript:alert(1)',
    '/absolute.html', '\\\\example.org', '../\\example.org', '\nrelative.html'])
def test_catalog_rejects_nonlocal_links_without_output(tmp_path, href):
    catalog = _catalog()
    catalog['runs'][0]['href'] = href
    bundle = {'schema_version': 'search_tree_view_v1', 'runs': [{'run_id': catalog['current_run_id']}]}
    page = tmp_path/'index.html'
    with pytest.raises(ValueError, match='local relative links'):
        write_html(bundle, page, viewer_catalog=catalog)
    assert not page.exists()


@pytest.mark.parametrize('invalid', ['wrong_current', 'duplicate', 'empty', 'wrong_schema', 'multi_run',
    'missing_task_id', 'missing_task_label', 'wrong_current_task'])
def test_catalog_rejects_invalid_membership_without_output(tmp_path, invalid):
    catalog = _catalog()
    bundle = {'schema_version': 'search_tree_view_v1', 'runs': [{'run_id': catalog['current_run_id']}]}
    if invalid == 'wrong_current':
        catalog['current_run_id'] = 'other'
    elif invalid == 'duplicate':
        catalog['runs'].append(dict(catalog['runs'][0]))
    elif invalid == 'multi_run':
        bundle['runs'].append({'run_id': 'other'})
    elif invalid == 'missing_task_id':
        del catalog['runs'][0]['task_id']
    elif invalid == 'missing_task_label':
        del catalog['runs'][0]['task_label']
    elif invalid == 'wrong_current_task':
        catalog['task_id'] = 'another_task'
    elif invalid == 'empty':
        catalog['runs'] = []
    else:
        catalog['schema_version'] = 'unknown'
    page = tmp_path/'index.html'
    with pytest.raises(ValueError, match='catalog'):
        write_html(bundle, page, viewer_catalog=catalog)
    assert not page.exists()


@pytest.mark.parametrize('invalid', [
    'missing_models', 'empty_models', 'duplicate_model', 'missing_configured_label',
    'missing_current_model', 'unknown_current_model', 'different_current_model',
    'unknown_run_model', 'wrong_run_model_label', 'missing_run_model', 'missing_run_model_label',
])
def test_catalog_rejects_invalid_model_identity_without_output(tmp_path, invalid):
    catalog = _catalog()
    bundle = {'schema_version': 'search_tree_view_v1', 'runs': [{'run_id': catalog['current_run_id']}]}
    if invalid == 'missing_models':
        del catalog['models']
    elif invalid == 'empty_models':
        catalog['models'] = []
    elif invalid == 'duplicate_model':
        catalog['models'].append(dict(catalog['models'][0]))
    elif invalid == 'missing_configured_label':
        del catalog['models'][0]['label']
    elif invalid == 'missing_current_model':
        del catalog['current_model_id']
    elif invalid == 'unknown_current_model':
        catalog['current_model_id'] = 'unknown_model'
    elif invalid == 'different_current_model':
        catalog['current_model_id'] = 'qwen38_27b'
    elif invalid == 'unknown_run_model':
        catalog['runs'][0]['model_id'] = 'unknown_model'
    elif invalid == 'wrong_run_model_label':
        catalog['runs'][0]['model_label'] = 'Wrong model label'
    elif invalid == 'missing_run_model':
        del catalog['runs'][0]['model_id']
    else:
        del catalog['runs'][0]['model_label']
    page = tmp_path / 'index.html'
    with pytest.raises(ValueError, match='catalog'):
        write_html(bundle, page, viewer_catalog=catalog)
    assert not page.exists()


def test_no_catalog_preserves_standalone_multi_run_payload(tmp_path):
    bundle = {'schema_version': 'search_tree_view_v1', 'runs': [
        {'run_id': 'a', 'method': 'DFT', 'nodes': []},
        {'run_id': 'b', 'method': 'Max', 'nodes': []}]}
    page = tmp_path/'index.html'
    write_html(bundle, page)
    document = page.read_text()
    assert _embedded(document, 'search-tree-bundle') == bundle
    assert '<script id="search-tree-viewer-catalog"' not in document
