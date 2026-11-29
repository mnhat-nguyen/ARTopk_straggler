"""
config.py -- all hyperparameters in one place.

Every field can be overridden by an environment variable of the same name
(upper-cased):

    EPOCHS=50 INJECT_TC=1 bash entrypoint.sh
"""
import os
from dataclasses import dataclass, field


def _env(key: str, default):
    val = os.environ.get(key.upper())
    if val is None:
        return default
    if isinstance(default, bool):
        return val.lower() in ('1', 'true', 'yes', 'on')
    try:
        return type(default)(val)
    except (ValueError, TypeError):
        return default


@dataclass
class ARTopkConfig:
    # ── Model / Dataset ───────────────────────────────────────────────────────
    model:       str = field(default_factory=lambda: _env('MODEL',      'resnet101'))
    dataset:     str = field(default_factory=lambda: _env('DATASET',    'cifar10'))
    data_root:   str = field(default_factory=lambda: _env('DATA_ROOT',  '/app/data_cache'))

    # ── Training ──────────────────────────────────────────────────────────────
    epochs:       int   = field(default_factory=lambda: _env('EPOCHS',       50))
    batch_size:   int   = field(default_factory=lambda: _env('BATCH_SIZE',   256))
    test_batch:   int   = field(default_factory=lambda: _env('TEST_BATCH',   256))
    lr:           float = field(default_factory=lambda: _env('LR',           0.05))
    momentum:     float = field(default_factory=lambda: _env('MOMENTUM',     0.9))
    weight_decay: float = field(default_factory=lambda: _env('WEIGHT_DECAY', 5e-4))
    seed:         int   = field(default_factory=lambda: _env('SEED',         1234))

    # ── LR schedule ───────────────────────────────────────────────────────────
    scheduler: str = field(default_factory=lambda: _env('SCHEDULER', 'cosine'))
    gamma:     float = field(default_factory=lambda: _env('GAMMA',   0.1))

    # ── Communication straggler simulation (StragglerInjector, tc mode) ───────
    inject_tc:            bool  = field(default_factory=lambda: _env('INJECT_TC',            True))
    inject_sleep:         bool  = field(default_factory=lambda: _env('INJECT_SLEEP',         False))
    sleep_target_rank:    int   = field(default_factory=lambda: _env('SLEEP_TARGET_RANK',    0))
    sleep_prob_on:        float = field(default_factory=lambda: _env('SLEEP_PROB_ON',        0.30))
    sleep_prob_off:       float = field(default_factory=lambda: _env('SLEEP_PROB_OFF',       0.20))
    sleep_check_interval: int   = field(default_factory=lambda: _env('SLEEP_CHECK_INTERVAL', 10))
    sleep_start_after:    int   = field(default_factory=lambda: _env('SLEEP_START_AFTER',    15))
    sleep_duration_ratio: float = field(default_factory=lambda: _env('SLEEP_DURATION_RATIO', 0.5))
    sleep_seed:           int   = field(default_factory=lambda: _env('SLEEP_SEED',           42))

    # ── TC bandwidth control ──────────────────────────────────────────────────
    tc_interface:        str   = field(default_factory=lambda: _env('TC_INTERFACE',     'enp8s0'))
    throttle_dst_ip:     str   = field(default_factory=lambda: _env('THROTTLE_DST_IP', ''))
    tc_bandwidth_max:    str   = field(default_factory=lambda: _env('TC_BANDWIDTH_MAX', '1000mbit'))
    tc_bandwidth_ratios: tuple = (0.21, 0.032)

    # ── Logging / Results ─────────────────────────────────────────────────────
    log_interval: int = field(default_factory=lambda: _env('LOG_INTERVAL', 20))
    results_dir:  str = field(default_factory=lambda: _env('RESULTS_DIR',  './results'))
