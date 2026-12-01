"""Independent RECAP loading, reusing local scheduling and guided RTC only."""

import copy

import torch

from lerobot.datasets.recap.snapshot import load_json
from lerobot.policies.pi05.rlinf.recap.inference import (
    RecapInferencePolicy,
    RecapObservationAdapter,
    raw_camera_features,
    validate_feature_order,
)
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep

from .engine import LocalPolicyEngine
from .observation import ObservationPreparer
from .rtc import LocalGuidedRTCProcessor


class LocalRecapEngine(LocalPolicyEngine):
    """Keep lifecycle, prefix reanchoring, warmup and action dispatch in the local engine."""

    def __init__(self, config, observation_features, action_keys):
        """Load a sealed policy and verify robot order/timebase before inference."""
        if config.rtc.mode != "guided":
            raise ValueError("RECAP v1 does not train RTC prefixes; use rtc.mode=guided")
        if config.inference.tokenizer_path is not None:
            raise ValueError("RECAP deployment must use its checkpoint's bundled tokenizer")
        if config.inference.image_mode != "lerobot_float32":
            raise ValueError("RECAP uses pi05_float_resize_with_pad; select image_mode=lerobot_float32")
        self.config = config
        self.device = torch.device(config.inference.device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
        policy, processor, artifact = load_policy_checkpoint(
            config.pretrained_name_or_path,
            device=str(self.device),
            precision_profile=config.inference.precision_profile,
            compile_model=config.inference.compile_model,
            compile_mode=config.inference.compile_mode,
        )
        self.artifact = artifact
        normalization = load_json(artifact.root / "normalization.json")
        cfg = policy.config.pi05
        if config.fps != artifact.manifest["metadata"].get("nominal_fps"):
            raise ValueError("Deployment fps differs from the RECAP training timebase")
        if config.actions_per_chunk > cfg.chunk_size:
            raise ValueError("actions_per_chunk exceeds the checkpoint horizon")
        validate_feature_order(action_keys, normalization["action_feature_names"], "action")
        cameras = raw_camera_features(
            {f"observation.images.{k}": v for k, v in observation_features.items() if isinstance(v, tuple)},
            policy.config,
            config.rename_map,
        )
        # Keep the declared raw camera resolution until the RECAP processor resizes and pads.
        self.prepare = ObservationPreparer(config, cfg, observation_features, raw_image_features=cameras)
        validate_feature_order(self.prepare.state_keys, normalization["state_feature_names"], "state")
        self.policy = RecapInferencePolicy(policy)
        self.policy.config.rtc_config = copy.deepcopy(config.rtc)
        self.policy.rtc_processor = LocalGuidedRTCProcessor(self.policy.config.rtc_config)
        self.policy.model.rtc_processor = self.policy.rtc_processor
        self.preprocessor = RecapObservationAdapter(processor, config.rename_map)
        self.postprocessor = processor.postprocess
        self.relative = next(
            (s for s in self.preprocessor.steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled),
            None,
        )
        normalizer = next(s for s in self.preprocessor.steps if isinstance(s, NormalizerProcessorStep))
        self.prefix_normalizer = copy.deepcopy(normalizer).to(device=self.device)
        self.action_dim = cfg.action_feature.shape[0]
        self.trained_delay = 0
        self.policy.eval()
