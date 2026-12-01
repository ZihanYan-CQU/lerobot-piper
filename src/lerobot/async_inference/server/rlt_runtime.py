"""Single-owner RLT service used by policy_server_deployment's opt-in RLT mode."""

import copy
import threading
from dataclasses import replace
from queue import Empty, Queue

from lerobot.rl.rlt.features import FrozenRLTFeatures as FrozenRLTFeatures
from lerobot.rl.rlt.rtc import RLTOverlapPlanner
from lerobot.rl.rlt.session import RLTRolloutSession

from ..shared.image_transport import (
    IMAGE_TRANSPORT_METADATA_KEY,
    image_transport_metadata,
    negotiate_image_transport,
    prepare_remote_observation,
)
from ..shared.rlt_remote import RLT_PROTOCOL_VERSION, RLTFailure, RLTRequest, RLTSetup

# Both import paths use the requesting protocol's reply classes.
RemoteRLTPlanner = RLTOverlapPlanner


class RemoteRLTServer(RLTRolloutSession):
    planner_type = RemoteRLTPlanner

    def __init__(self, server, setup: RLTSetup, context):
        cfg = server.config.rlt
        if server.prefix != "policy_server_deployment":
            raise ValueError("RLT currently supports policy_server_deployment only")
        if not cfg.enabled:
            raise ValueError("Enable server --rlt.enabled=true before requesting RLT")
        if (
            setup.version != RLT_PROTOCOL_VERSION
            or setup.policy.policy_type != "pi05"
            or setup.fps != server.config.fps
            or setup.execution_horizon != cfg.execution_horizon
            or setup.prefix_steps != cfg.prefix_steps
        ):
            raise ValueError("RLT client/server protocol, fps and window settings must match")
        if (
            not isinstance(setup.session, str)
            or len(setup.session) != 32
            or any(ch not in "0123456789abcdef" for ch in setup.session)
        ):
            raise ValueError("Invalid RLT session identifier")
        self.work_available = threading.Event()
        super().__init__(
            cfg,
            checkpoint=setup.policy.pretrained_name_or_path,
            action_names=setup.action_names,
            device=setup.policy.device,
            session=setup.session,
            compile_model=server.config.pi05_inference.compile_model,
            compile_mode=server.config.pi05_inference.compile_mode,
            on_snapshot=self.work_available.set,
        )
        self.image_plan = {}
        if setup.client_image_resize:
            self.image_plan = negotiate_image_transport(
                "pi05",
                self.features.policy.config,
                setup.policy.lerobot_features,
                self.features.preprocessor,
                mode=setup.image_transport_mode,
            )
        if context is not None:
            context.send_initial_metadata(
                ((IMAGE_TRANSPORT_METADATA_KEY, image_transport_metadata(self.image_plan)),)
            )
        self.setup, self.server = setup, server
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        self.requests = Queue(maxsize=1)
        self.result = None
        self.busy = False
        self.latest_generation = -1
        self.failed = None
        self.thread = threading.Thread(target=self._run, name="RemoteRLTInference", daemon=True)
        if self.learner is not None:
            self.learner.start()
        self.thread.start()

    def submit(self, request):
        if not isinstance(request, RLTRequest) or request.session != self.setup.session:
            raise ValueError("RLT request belongs to a different session")
        with self.changed:
            if self.stop_event.is_set() or self.failed is not None:
                raise RuntimeError("RLT worker stopped or failed")
            if request.generation < self.latest_generation:
                raise ValueError("Stale RLT generation")
            # Do not silently replace training observations/receipts as ordinary RTC does.
            if self.busy or self.result is not None:
                raise RuntimeError("RLT permits exactly one outstanding request; drain it before continuing")
            if not request.dry_run:
                self.latest_generation = request.generation
            self.busy = True
            self.requests.put_nowait(copy.deepcopy(request))
            self.work_available.set()

    def _run(self):
        try:
            while not self.stop_event.is_set():
                # Clear before checking both sources so a concurrent publication
                # or request cannot lose its wakeup. Idle rollout owners can sync
                # weights without waiting for another episode/request.
                self.work_available.clear()
                self.sync_online_actor()
                try:
                    request = self.requests.get_nowait()
                except Empty:
                    if not self.stop_event.is_set():
                        self.work_available.wait()
                    continue
                observation = prepare_remote_observation(
                    request.observation,
                    self.setup.policy.lerobot_features,
                    self.features.policy.config.image_features,
                    self.image_plan,
                )
                request = replace(request, observation=observation)
                result = self.planner.process(
                    request,
                    admit=lambda request=request: (
                        not self.stop_event.is_set()
                        and (request.dry_run or request.generation == self.latest_generation)
                    ),
                    commit_guard=self.lock,
                )
                if self.learner is not None and not request.dry_run:
                    self.learner.notify_replay()
                with self.changed:
                    if not self.stop_event.is_set():
                        self.result = result
                    self.busy = False
                    self.changed.notify_all()
        except Exception as exc:
            self.server._remember_fatal_cuda_error(exc)
            self.server.logger.exception("RLT inference/replay failed")
            with self.changed:
                self.failed = str(exc)
                self.result = RLTFailure(f"{type(exc).__name__}: {exc}")
                self.busy = False
                self.changed.notify_all()

    def get(self, context):
        with self.changed:
            while self.result is None and not self.stop_event.is_set():
                if context is not None and not context.is_active():
                    return None
                self.changed.wait(timeout=0.05)
            if context is not None and not context.is_active():
                return None
            result, self.result = self.result, None
            return result

    def close(self):
        with self.changed:
            self.stop_event.set()
            self.work_available.set()
            self.changed.notify_all()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise RuntimeError("RLT worker did not stop; refusing a concurrent GPU owner")
        destination = self.close_learner()
        if destination is not None:
            self.server.logger.info("RLT online learner checkpoint saved to %s", destination)
