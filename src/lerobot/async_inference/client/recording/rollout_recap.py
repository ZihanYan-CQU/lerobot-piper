"""Remote RECAP dataset writer and rollout labels."""

from lerobot.common.metadata_recap import atomic_write_json
from lerobot.datasets.recap.recording import (
    RECAP_METADATA_SCHEMA_VERSION,
    RecapControlSample,
    RecapOutcome,
    RecapPhase,
    RolloutRecordingMixin,
)

from ..configs.collection_recap import RecapDatasetConfig
from .corrections import DaggerCorrectionRecorder

__all__ = [
    "RECAP_METADATA_SCHEMA_VERSION",
    "RecapControlSample",
    "RecapDatasetConfig",
    "RecapOutcome",
    "RecapPhase",
    "RecapRolloutRecorder",
]


class RecapRolloutRecorder(RolloutRecordingMixin, DaggerCorrectionRecorder):
    @staticmethod
    def _write_sidecar(path, value):
        atomic_write_json(path, value)
