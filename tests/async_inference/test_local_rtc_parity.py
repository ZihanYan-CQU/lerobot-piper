"""Compare ordinary local and remote deployment against the same small PI05 checkpoint."""

import pickle  # nosec
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from lerobot.async_inference.server.pi05_inference import PI05InferenceConfig
from lerobot.async_inference.server.policy_server_deployment import (
    PolicyServerDeployment,
    PolicyServerDeploymentConfig,
)
from lerobot.async_inference.shared.helpers import RemotePolicyConfig, TimedObservation
from lerobot.async_inference.shared.image_transport import encode_observation_images
from lerobot.async_inference.shared.rtc_remote import (
    DEPLOYMENT_RTC_PROTOCOL_VERSION,
    RemoteRTCObservation,
    RemoteRTCPolicySetup,
    RTCActionRef,
)
from lerobot.async_inference_local.inference.engine import LocalPolicyEngine
from lerobot.async_inference_local.shared.configs import InferenceConfig, LocalDeploymentConfig
from lerobot.async_inference_local.shared.types import Observation, PlanSlice, Prefix, Request
from lerobot.configs import NormalizationMode
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.policies.pi05.rlinf import utils as rlinf_utils
from lerobot.policies.rtc import RTCConfig
from lerobot.transport import services_pb2
from tests.mocks.mock_robot import MockRobotConfig
from tests.policies.pi0_pi05.test_pi05_rlinf import (
    config as small_policy_config,
    tiny_networks,  # noqa: F401
)


@pytest.mark.parametrize("mode", ["guided", "trained"])
@pytest.mark.parametrize("image_mode", ["lerobot_float32", "openpi_uint8"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
        ),
    ],
)
@pytest.mark.usefixtures("tiny_networks")
def test_local_and_remote_first_and_continuation_actions_match(
    tmp_path, monkeypatch, mode, device, image_mode
):
    monkeypatch.setattr(rlinf_utils, "_torch_compile_enabled", False)
    keys = ("x.pos", "y.pos", "gripper.pos")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    cfg = small_policy_config(
        precision_profile="checkpoint",
        rtc_training_max_delay=2,
        use_relative_actions=True,
        action_feature_names=list(keys),
        text_tokenizer_name=str(tmp_path / "tokenizer"),
        tokenizer_max_length=16,
        normalization_mapping={
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
            "VISUAL": NormalizationMode.IDENTITY,
        },
    )
    PI05Policy(cfg).save_pretrained(tmp_path)
    pre, post = make_pi05_pre_post_processors(
        cfg,
        dataset_stats={
            "observation.state": {
                "q01": torch.tensor([-2.0, -0.8, 0.0]),
                "q99": torch.tensor([2.0, 1.2, 0.08]),
            },
            "action": {"q01": torch.tensor([-0.6, -0.42, 0.0]), "q99": torch.tensor([0.7, 0.9, 0.08])},
        },
    )
    pre.save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    post.save_pretrained(tmp_path, config_filename="policy_postprocessor.json")

    rtc = RTCConfig(mode=mode, execution_horizon=2)
    local_config = LocalDeploymentConfig(
        robot=MockRobotConfig(),
        pretrained_name_or_path=str(tmp_path),
        task="pick",
        fps=2,
        actions_per_chunk=4,
        latency_margin_steps=1,
        rtc=rtc,
        inference=InferenceConfig(
            device=device, precision_profile="checkpoint", image_mode=image_mode, compile_model=False
        ),
    )
    local = LocalPolicyEngine(local_config, {**dict.fromkeys(keys, float), "front": (8, 16, 3)}, list(keys))
    remote = PolicyServerDeployment(
        PolicyServerDeploymentConfig(
            fps=2,
            rtc=rtc,
            inference_latency=0,
            rtc_delay_margin_steps=1,
            pi05_inference=PI05InferenceConfig(warmup_runs=0),
        )
    )
    features = {
        "observation.state": {"dtype": "float32", "shape": (3,), "names": list(keys)},
        "observation.images.front": {
            "dtype": "image",
            "shape": (8, 16, 3),
            "names": ["height", "width", "channels"],
        },
    }
    setup = RemoteRTCPolicySetup(
        RemotePolicyConfig("pi05", str(tmp_path), features, 4, device=device),
        2,
        keys,
        protocol_version=DEPLOYMENT_RTC_PROTOCOL_VERSION,
        rtc_mode=mode,
        trained_queue_threshold=2,
        client_image_resize=image_mode == "openpi_uint8",
        image_transport_mode=image_mode,
    )
    try:
        metadata = []
        remote.SendPolicyInstructions(
            services_pb2.PolicySetup(data=pickle.dumps(setup)),
            SimpleNamespace(send_initial_metadata=metadata.extend),
        )
        if setup.client_image_resize:
            assert metadata and remote._image_transport_plan
        local.reset()
        prefix = Prefix(0, ())
        remote_actions = torch.empty(0, 3)
        for step in (0, 1):
            values = {
                "x.pos": 0.3 * step,
                "y.pos": 0.1,
                "gripper.pos": 0.04,
                "front": np.arange(384, dtype=np.uint8).reshape(8, 16, 3),
            }
            now = time.monotonic()
            request = Request(0, Observation(step, now, now, values), prefix, "pick", now)
            raw, _, _ = encode_observation_images({**values, "task": "pick"}, remote._image_transport_plan)
            observation = TimedObservation(time.time(), step, raw)
            refs = tuple(RTCActionRef(0, i) for i in range(1, 4)) if step and mode == "guided" else ()
            envelope = RemoteRTCObservation(
                observation=observation,
                observation_id=step,
                executed_action_step=step - 1,
                action_refs=refs,
                trained_prefix=remote_actions[1:] if mode == "trained" else None,
            )
            # An intentionally large delay exercises the guided model-horizon cap.
            remote._latency_tracker.add(3.0)
            with torch.random.fork_rng(devices=[0] if device == "cuda:0" else []):
                torch.manual_seed(20 + step)
                prediction = local.predict(request, latency_s=3.0)
                torch.manual_seed(20 + step)
                result = remote._predict_remote_chunk(envelope)
            remote_actions = torch.stack([row.get_action() for row in result.actions])
            assert prediction.conditioned_delay == result.conditioned_delay == 2 * step
            np.testing.assert_allclose(prediction.chunk.cpu, remote_actions.numpy(), rtol=1e-5, atol=1e-6)
            prefix = Prefix(1, (PlanSlice(prediction.chunk, 1, 4),))
    finally:
        remote.stop()
