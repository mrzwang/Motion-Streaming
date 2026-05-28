"""Motion adapter package."""

from motion_adapter.backbone import BaseBackboneAdapter, StackedToyBackboneAdapter
from motion_adapter.integration import (
    AdapterConfig,
    AdapterInjectedBlock,
    MotionConditioner,
    attach_adapters_to_blocks,
    build_adapters,
)
from motion_adapter.modules import (
    CrossAttentionAdapter,
    MotionConditionedToyModel,
    TrackEncoder,
)
from motion_adapter.tracks import (
    DEFAULT_FEATURE_DIM,
    TRACK_FEATURE_NAMES,
    load_tracks_npz,
    save_tracks_npz,
)

__all__ = [
    "AdapterConfig",
    "AdapterInjectedBlock",
    "BaseBackboneAdapter",
    "MotionConditioner",
    "StackedToyBackboneAdapter",
    "attach_adapters_to_blocks",
    "build_adapters",
    "CrossAttentionAdapter",
    "MotionConditionedToyModel",
    "TrackEncoder",
    "DEFAULT_FEATURE_DIM",
    "TRACK_FEATURE_NAMES",
    "load_tracks_npz",
    "save_tracks_npz",
]

