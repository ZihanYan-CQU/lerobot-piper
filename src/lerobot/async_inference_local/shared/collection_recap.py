"""Configuration for a complete, outcome-labelled local RECAP rollout."""

from dataclasses import dataclass

from .dagger_configs import LocalDaggerConfig


@dataclass(kw_only=True)
class LocalCollectionRecapConfig(LocalDaggerConfig):
    """Choose the collection directory, outcome controls and source policy."""

    success_key: str = "s"
    failure_key: str = "f"
    policy_kind: str = "pi05"
    model_revision: str | None = None
    policy_version: str | None = None

    def __post_init__(self):
        """Validate the dataset, model selection and explicit outcome controls."""
        super().__post_init__()
        if not self.dataset.repo_id or self.dataset.root is None:
            raise ValueError("RECAP requires dataset.repo_id and an explicit dataset.root")
        if self.save_partial_on_stop or self.input_device == "pedal":
            raise ValueError("RECAP needs an explicit keyboard or prompt outcome before saving")
        keys = (self.advance_key, self.reset_key, self.stop_key, self.success_key, self.failure_key)
        if not all(keys) or len(set(keys)) != len(keys):
            raise ValueError("RECAP operator keys must be nonempty and distinct")
        if self.policy_kind not in {"pi05", "conditioned"}:
            raise ValueError("policy_kind must be pi05 or conditioned")
        if self.policy_kind == "conditioned" and (
            self.inference.tokenizer_path
            or self.rtc.mode != "guided"
            or self.inference.image_mode != "lerobot_float32"
        ):
            raise ValueError(
                "Conditioned RECAP collection uses guided RTC, lerobot_float32 and the bundled tokenizer"
            )
