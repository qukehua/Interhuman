"""Optional SwanLab experiment tracking helpers."""
from __future__ import annotations

import atexit
from typing import Any, Mapping, Optional


_ENABLED = False
_RUN = None


def add_swanlab_args(parser):
    parser.add_argument('--swanlab', action='store_true', help='Enable SwanLab experiment tracking')
    parser.add_argument('--swanlab_project', type=str, default='InterDist', help='SwanLab project name')
    parser.add_argument(
        '--swanlab_mode',
        type=str,
        default='cloud',
        choices=['cloud', 'local', 'disabled'],
        help='SwanLab sync mode (cloud needs login; local works offline)',
    )
    parser.add_argument('--swanlab_exp_name', type=str, default=None, help='Override SwanLab experiment name')
    return parser


def init_swanlab(opt, stage: str):
    """Init SwanLab if --swanlab is set. Returns True when logging is active."""
    global _ENABLED, _RUN
    if not getattr(opt, 'swanlab', False):
        return False
    mode = getattr(opt, 'swanlab_mode', 'cloud')
    if mode == 'disabled':
        return False

    try:
        import swanlab
    except ImportError as e:
        raise ImportError('SwanLab is not installed. Run: pip install swanlab') from e

    exp_name = getattr(opt, 'swanlab_exp_name', None) or f'{opt.dataname}-{stage}-{opt.exp_name}'
    config = {k: v for k, v in sorted(vars(opt).items()) if _is_jsonable(v)}
    config['stage'] = stage

    _RUN = swanlab.init(
        project=getattr(opt, 'swanlab_project', 'InterDist'),
        experiment_name=exp_name,
        config=config,
        mode=mode,
    )
    _ENABLED = True
    atexit.register(finish_swanlab)
    return True


def log_swanlab(metrics: Mapping[str, Any], step: Optional[int] = None):
    if not _ENABLED:
        return
    import swanlab

    payload = {k: _to_float(v) for k, v in metrics.items() if v is not None}
    if not payload:
        return
    if step is None:
        swanlab.log(payload)
    else:
        swanlab.log(payload, step=int(step))


def finish_swanlab():
    global _ENABLED, _RUN
    if not _ENABLED:
        return
    try:
        import swanlab
        swanlab.finish()
    except Exception:
        pass
    _ENABLED = False
    _RUN = None


class SwanLabSummaryWriter:
    """Proxy around TensorBoard SummaryWriter that also mirrors scalars to SwanLab."""

    def __init__(self, writer):
        self._writer = writer

    def add_scalar(self, tag, scalar_value, global_step=None, *args, **kwargs):
        self._writer.add_scalar(tag, scalar_value, global_step, *args, **kwargs)
        log_swanlab({tag: scalar_value}, step=global_step)

    def __getattr__(self, name):
        return getattr(self._writer, name)


def wrap_writer(writer, enabled: bool):
    return SwanLabSummaryWriter(writer) if enabled else writer


def _to_float(v):
    try:
        if hasattr(v, 'item'):
            return float(v.item())
        return float(v)
    except Exception:
        return v


def _is_jsonable(v) -> bool:
    return isinstance(v, (bool, int, float, str, type(None))) or (
        isinstance(v, (list, tuple)) and all(_is_jsonable(x) for x in v)
    )
