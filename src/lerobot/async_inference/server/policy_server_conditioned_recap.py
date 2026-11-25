# Copyright 2026 The HuggingFace Inc. team. All rights reserved.

"""Explicit server for trained RECAP artifacts; the collection-only server is unchanged."""

import json
import pickle  # The existing trusted async transport uses this setup encoding.
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import draccus

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.datasets.recap.snapshot import load_json
from lerobot.policies.pi05.rlinf.recap.inference import (
    RecapInferencePolicy,
    RecapObservationAdapter,
    validate_feature_order,
)
from lerobot.policies.pi05.rlinf.recap.policy_checkpoint import load_policy_checkpoint
from lerobot.utils.constants import OBS_STATE

from ..shared.helpers import get_logger
from ..shared.rtc_remote import RemoteRTCPolicySetup
from .policy_server_deployment import _serve_policy_server
from .policy_server_recap import PolicyServerRecap, PolicyServerRecapConfig


@dataclass
class PolicyServerConditionedRecapConfig(PolicyServerRecapConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.rtc.mode != "guided" or self.rlt.enabled:
            raise ValueError("RECAP v1 requires guided RTC and no RLT")
        if self.recap_model_revision is not None:
            raise ValueError("The conditioned RECAP server loads materialized local artifacts only")


class PolicyServerConditionedRecap(PolicyServerRecap):
    prefix = "policy_server_conditioned_recap"
    logger = get_logger(prefix)

    @property
    def policy_image_features(self):
        # Existing raw transport resizes to these dimensions. Keeping actual raw
        # sizes avoids a second, aspect-changing resize before PI05's own pad.
        return self._recap_raw_image_features

    def _load_or_reuse_policy(self, policy_specs):
        self.recap_policy_identity = None
        self._raise_restart_required()
        if policy_specs.policy_type != "pi05":
            raise ValueError("The conditioned RECAP server accepts only PI05 RECAP artifacts")
        if self.policy is not None:
            self._drop_cached_policy_runtime()
        inference = self.config.pi05_inference
        compile_model = (
            inference.compile_model if inference.compile_model is not None else inference.profile == "openpi"
        )
        policy, processor, artifact = load_policy_checkpoint(
            policy_specs.pretrained_name_or_path,
            device=policy_specs.device,
            precision_profile=inference.profile,
            compile_model=compile_model,
            compile_mode=inference.compile_mode or "max-autotune",
        )
        normalization = load_json(artifact.root / "normalization.json")
        if self.config.fps != artifact.manifest["metadata"].get("nominal_fps"):
            raise ValueError("Server fps differs from the RECAP training timebase")
        if not 0 < policy_specs.actions_per_chunk <= policy.config.pi05.chunk_size:
            raise ValueError("Requested action horizon exceeds the RECAP checkpoint")
        validate_feature_order(
            policy_specs.lerobot_features[OBS_STATE].get("names"),
            normalization["state_feature_names"],
            "state",
        )
        image_features = {}
        for key, feature in policy_specs.lerobot_features.items():
            if key.startswith("observation.images."):
                h, w, c = feature["shape"]
                if c != 3 or h < 1 or w < 1:
                    raise ValueError("RECAP requires HWC RGB cameras")
                image_features[key] = PolicyFeature(FeatureType.VISUAL, (c, h, w))
        mapped = [policy_specs.rename_map.get(k, k) for k in image_features]
        expected = policy.config.pi05.image_features.keys() - policy.config.empty_camera_keys
        if len(set(mapped)) != len(mapped) or set(mapped) != expected:
            raise ValueError("Robot cameras/rename_map differ from the RECAP checkpoint")
        self._recap_raw_image_features = image_features
        self._recap_normalization = normalization
        self._recap_artifact = artifact
        self.device, self.policy_type = policy_specs.device, policy_specs.policy_type
        self.lerobot_features, self.actions_per_chunk = (
            policy_specs.lerobot_features,
            policy_specs.actions_per_chunk,
        )
        self.policy = RecapInferencePolicy(policy).eval()
        self.preprocessor = RecapObservationAdapter(processor, policy_specs.rename_map)
        self.postprocessor = processor.postprocess
        self.model_loads += 1
        self.recap_policy_identity = {
            "schema_version": 1,
            "model_version": artifact.identity,
            "identity_source": "server_checkpoint_files",
            "hash_scope": "sealed RECAP policy artifact: manifest, relative paths and file contents",
            "policy_type": "pi05",
            "requested_path": str(policy_specs.pretrained_name_or_path),
            "resolved_path": str(artifact.root),
            "hub_commit": None,
            "label": self.config.recap_policy_version,
            "server_load_id": str(uuid.uuid4()),
            "loaded_at_utc": datetime.now(UTC).isoformat(),
            "rtc_mode": "guided",
            "fps": self.config.fps,
            "server_config": json.loads(json.dumps(asdict(self.config), default=str)),
        }
        return False

    def _configure_policy_rtc(self):
        validate_feature_order(
            self._setup.action_feature_names, self._recap_normalization["action_feature_names"], "action"
        )
        super()._configure_policy_rtc()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        setup = pickle.loads(request.data)  # nosec B301 - existing async transport contract
        if not isinstance(setup, RemoteRTCPolicySetup) or setup.client_image_resize:
            raise ValueError("RECAP requires a guided RTC client with client_image_resize=false")
        return super().SendPolicyInstructions(request, context)


PolicyServer = PolicyServerConditionedRecap


@draccus.wrap()
def serve(cfg: PolicyServerConditionedRecapConfig):
    _serve_policy_server(PolicyServerConditionedRecap(cfg))


if __name__ == "__main__":
    serve()
