"""DISCERN Utilities: configuration, checkpointing, training engine, metrics, and visualization."""

from .config import (
    default_config,
    build_config,
    deep_merge,
    set_seed,
    freeze_config,
    config_hash,
    run_id,
    DEFAULT_DATA_ROOT,
    DATASETS,
)
from .checkpoint import (
    save_checkpoint,
    load_checkpoint,
    latest_valid_checkpoint,
    is_readable,
)
from .infer import sliding_window_predict
from .metrics import (
    GlobalAccumulator,
    PerImageCollector,
    scores_from_counts,
    boundary_iou,
    confusion_percent,
    per_image_score,
)
from .engine import (
    fit,
    evaluate_run,
    build_train_loader,
    build_eval_items,
    quick_val_f1,
    count_params,
)
from .viz import (
    set_style,
    error_map_rgb,
    save_fig,
    make_run_figures,
    NPG,
    ACCENT,
    CD_COLORS,
)

__all__ = [
    "default_config",
    "build_config",
    "deep_merge",
    "set_seed",
    "freeze_config",
    "config_hash",
    "run_id",
    "DEFAULT_DATA_ROOT",
    "DATASETS",
    "save_checkpoint",
    "load_checkpoint",
    "latest_valid_checkpoint",
    "is_readable",
    "sliding_window_predict",
    "GlobalAccumulator",
    "PerImageCollector",
    "scores_from_counts",
    "boundary_iou",
    "confusion_percent",
    "per_image_score",
    "fit",
    "evaluate_run",
    "build_train_loader",
    "build_eval_items",
    "quick_val_f1",
    "count_params",
    "set_style",
    "error_map_rgb",
    "save_fig",
    "make_run_figures",
    "NPG",
    "ACCENT",
    "CD_COLORS",
]
