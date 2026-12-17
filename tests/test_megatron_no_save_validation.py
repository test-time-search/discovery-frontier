"""No-save integration boundary; full installed-parser proof is a separate CPU artifact."""
import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(native):
    path = ROOT / 'slime/backends/megatron_utils/arguments.py'
    node, = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_args']
    namespace = {'_native_validate_args': native, 'logger': logging.getLogger(__name__)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['validate_args']


@pytest.mark.parametrize('fail', [False, True])
def test_diagnostics_only_path_restored_and_native_validation_preserved(fail):
    args = SimpleNamespace(save='/diagnostics', save_interval=None)
    def native(args, *, defaults):
        assert args.save is None and args.save_interval is None
        args.validated_field = defaults['value']
        if fail:
            raise AssertionError('unrelated native error')
        return args
    validate = load(native)
    if fail:
        with pytest.raises(AssertionError, match='unrelated native error'):
            validate(args, defaults={'value': 8})
    else:
        assert validate(args, defaults={'value': 8}) is args
    assert args.save == '/diagnostics' and args.save_interval is None
    assert args.validated_field == 8


@pytest.mark.parametrize('save,interval', [('/checkpoint', 25), (None, None), ('/checkpoint', 0)])
def test_ordinary_and_invalid_positive_save_settings_reach_native_unchanged(save, interval):
    args = SimpleNamespace(save=save, save_interval=interval)
    def native(value):
        assert value.save == save and value.save_interval == interval
        return 'native-result'
    assert load(native)(args) == 'native-result'


@pytest.mark.parametrize('field', ['save_retain_interval', 'save_params_interval',
                                 'tt_checkpoint_enabled', 'tt_checkpoint_stop_after'])
def test_no_save_rejects_checkpoint_controls(field):
    args = SimpleNamespace(save='/diagnostics', save_interval=None, **{field: 1})
    with pytest.raises(ValueError, match='positive save_interval'):
        load(lambda *_: pytest.fail('invalid checkpoint combination'))(args)
    assert args.save == '/diagnostics'


@pytest.mark.parametrize('field', ['save_retain_interval', 'save_params_interval', 'tt_checkpoint_stop_after'])
def test_no_save_does_not_hide_zero_checkpoint_controls(field):
    args = SimpleNamespace(save='/diagnostics', save_interval=None, **{field: 0})
    with pytest.raises(ValueError, match='positive save_interval'):
        load(lambda *_: pytest.fail('invalid checkpoint combination'))(args)
