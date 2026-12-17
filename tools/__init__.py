"""Repository tools package with support for dependency-owned submodules.

Megatron-LM also installs a top-level ``tools`` package.  Making this
repository's package explicit keeps ``tools.tt_launch`` and the Qwen3.8
runtime hooks resolvable when Megatron is on ``PYTHONPATH``.  Extending the
package path preserves access to Megatron-owned ``tools.*`` modules.
"""

from pkgutil import extend_path


__path__ = extend_path(__path__, __name__)
