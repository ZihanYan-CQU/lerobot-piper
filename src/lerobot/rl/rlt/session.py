"""Load one frozen Stage 1, optional actor, replay and live learner for a rollout."""

import copy
from dataclasses import replace
from pathlib import Path

from lerobot.policies.rlt_actor import RLTActorConfig, RLTActorPolicy
from lerobot.utils.constants import OBS_STATE

from .features import FrozenRLTFeatures
from .online import RLTOnlineLearner
from .replay import FixedWindowReplayBuffer, replay_spec
from .rtc import RLTOverlapPlanner, warmstart_rtc_actor


class RLTRolloutSession:
    """Own the frozen feature model, replay and optional online learner."""

    planner_type = RLTOverlapPlanner

    def __init__(
        self, cfg, *, checkpoint, action_names, device, session, compile_model, compile_mode, on_snapshot
    ):
        actor = None

        def configure_features(source, identity):
            nonlocal actor
            if source.type != "pi05" or source.backend != "rlinf" or not source.use_rlt or source.use_peft:
                raise ValueError("RLT deployment requires a merged/full Stage 1 RLinf PI05 RLT checkpoint")
            expected_names = source.action_feature_names
            if not expected_names or [x.removesuffix(".pos") for x in expected_names] != [
                x.removesuffix(".pos") for x in action_names
            ]:
                raise ValueError("Robot action order must match saved Stage 1 action_feature_names")
            actor_cfg = RLTActorConfig(
                feature_model_id=identity,
                io_contract=cfg.io_contract,
                z_dim=source.rlt_embed_dim,
                proprio_dim=source.input_features[OBS_STATE].shape[0],
                action_dim=source.output_features["action"].shape[0],
                execution_horizon=cfg.execution_horizon,
                reference_horizon=source.chunk_size,
                rtc_prefix_steps=cfg.prefix_steps,
                device=device,
                push_to_hub=False,
            )
            if cfg.actor_checkpoint:
                saved_cfg = RLTActorConfig.from_pretrained(cfg.actor_checkpoint)
                saved_cfg.device = device
                if saved_cfg.feature_model_id != identity:
                    raise ValueError("RLT actor belongs to different frozen Stage 1 weights/processors")
                loaded = RLTActorPolicy.from_pretrained(cfg.actor_checkpoint, config=saved_cfg, strict=True)
                actor_cfg = replace(
                    actor_cfg, hidden_dims=saved_cfg.hidden_dims, exploration_std=saved_cfg.exploration_std
                )
                if replay_spec(saved_cfg) == replay_spec(actor_cfg):
                    actor = loaded
                elif cfg.warmstart_stage2_actor:
                    actor = RLTActorPolicy(actor_cfg)
                    warmstart_rtc_actor(loaded, actor)
                else:
                    raise ValueError(
                        "RTC actor schema differs; explicitly enable warmstart_stage2_actor for policy-only transfer"
                    )
                actor.to(device).eval()
            return actor_cfg

        self.features = FrozenRLTFeatures.from_pretrained(
            checkpoint,
            config_factory=configure_features,
            device=device,
            compile_model=bool(compile_model),
            compile_mode=compile_mode or "default",
        )
        actor_cfg = self.features.config
        self.replay = FixedWindowReplayBuffer(actor_cfg, capacity=cfg.replay_capacity, seed=cfg.online.seed)
        self.learner = None
        self._online_version = -1
        self._online_closed = False
        self._rollout_actor = actor
        if cfg.online.enabled:
            self.learner = RLTOnlineLearner(
                self.replay,
                cfg.online,
                actor=actor,
                require_rollout_ack=True,
                on_snapshot=on_snapshot,
            )
            self.replay = self.learner.replay
            self._rollout_actor = copy.deepcopy(self.learner.algorithm.policy).to(device).eval()
            # The inference owner installs only an available learner snapshot,
            # including on resume. Otherwise collection keeps using the frozen VLA.
            actor = None
        self.planner = self.planner_type(
            self.features,
            self.replay,
            actor=actor,
            session=session,
            journal_dir=Path(cfg.replay_dir) / session,
            policy_version=cfg.actor_version,
            episode_id_offset=self.replay.next_episode_id if cfg.online.resume_checkpoint else 0,
        )

    def sync_online_actor(self):
        """Install and acknowledge the latest learner weights on the sole inference worker."""
        if self.learner is None:
            return
        snapshot = self.learner.snapshot(after_version=self._online_version)
        if snapshot is not None:
            # Only the inference owner installs weights, between inference calls.
            # The executing plan/receipt keeps its original actions and version.
            self._rollout_actor.load_rollout_weights(snapshot)
            self.planner.actor = self._rollout_actor
            self.planner.policy_version = snapshot["version"]
            self._online_version = snapshot["version"]
            self.learner.acknowledge_snapshot(snapshot["version"])

    def close_learner(self):
        if self.learner is not None and not self._online_closed:
            destination = Path(self.learner.config.checkpoint_dir) / self.planner.session / "final"
            self.learner.close(checkpoint=destination)
            self._online_closed = True
            return destination
