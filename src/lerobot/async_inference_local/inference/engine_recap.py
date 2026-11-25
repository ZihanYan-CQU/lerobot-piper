"""Independent RECAP loading, reusing local scheduling and guided RTC only."""

import copy

import numpy as np
import torch

from lerobot.datasets.recap.snapshot import load_json
from lerobot.policies.pi05.rlinf.recap.inference import (
    RecapInferencePolicy,
    RecapObservationAdapter,
    validate_feature_order,
)
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep
from lerobot.utils.constants import OBS_STATE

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
        # Reuse the established camera-mapping/state validation, not its optional
        # early image resize. Train and deploy both let PI05 resize/pad raw RGB.
        layout = ObservationPreparer(config, cfg, observation_features)
        validate_feature_order(layout.state_keys, normalization["state_feature_names"], "state")
        self._layout = layout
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

    def prepare(self, values, task):
        """Copy raw RGB and ordered state without changing the training image contract."""
        batch = {
            OBS_STATE: torch.tensor([[values[k] for k in self._layout.state_keys]], dtype=torch.float32),
            "task": [task],
        }
        for name, (key, _) in self._layout.images.items():
            image = values[name]
            if (
                not isinstance(image, np.ndarray)
                or image.dtype not in (np.uint8, np.float32)
                or image.ndim != 3
                or image.shape[-1] != 3
            ):
                raise ValueError("RECAP cameras must return HWC RGB uint8 or float32")
            tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
            if image.dtype == np.uint8:
                tensor = tensor / 255
            batch[key] = tensor.unsqueeze(0)
        return batch
