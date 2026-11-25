# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RTC transport, interpolation, rollout reset and RLT client settings."""

import math
from dataclasses import asdict, dataclass, field

from ...shared.configs import RobotClientConfigBase
from ...shared.image_transport import IMAGE_TRANSPORT_MODES
from ...shared.rlt_config import RLTClientConfig
from ...shared.rtc_trained import TrainedRTCClientConfig


@dataclass
class _RTCClientConfig(RobotClientConfigBase):
    """Single-request RTC transport and optional diagnostics."""

    rpc_retry_backoff: float = 0.1
    resize_images_on_client: bool = field(
        default=True,
        metadata={"help": "Negotiate Pi05 checkpoint-native image preparation before upload"},
    )
    image_transport_mode: str = field(
        default="lerobot_float32",
        metadata={
            "help": "lerobot_float32: existing resize + lossless compression; "
            "openpi_uint8: PIL resize/pad + raw RGB uint8 (requires updated server)"
        },
    )
    debug_visualize_queue_size: bool = field(
        default=False,
        metadata={"help": "Plot the most recent 100,000 command-tick queue sizes after shutdown"},
    )
    debug_rtc_diagnostics: bool = field(
        default=False,
        metadata={
            "help": "Enable RTC command/tracking/starvation checks, timing, splice diagnostics and DEBUG logs"
        },
    )
    guided_late_action_tolerances: dict[str, float] = field(
        default_factory=dict,
        metadata={
            "help": (
                "Optional tolerance for every robot action feature, in robot action units. "
                "Allows late guided chunks only when their consumed overlap and first live "
                "endpoint agree with the committed plan. Empty retains the +3-step guard."
            )
        },
    )
    request_timeout_s: float = field(
        default=30.0,
        metadata={
            "help": (
                "Maximum capture-to-result request lifetime and per-RPC wait in seconds. "
                "Expired requests are replaced with a fresh observation/prefix. "
                "Set above normal capture, upload, and inference latency, including cold inference."
            )
        },
    )
    rtc_mode: str = "guided"
    trained: TrainedRTCClientConfig = field(default_factory=TrainedRTCClientConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.image_transport_mode not in IMAGE_TRANSPORT_MODES:
            raise ValueError(f"image_transport_mode must be one of {IMAGE_TRANSPORT_MODES}")
        if (
            self.resize_images_on_client
            and self.image_transport_mode == "openpi_uint8"
            and self.policy_type != "pi05"
        ):
            raise ValueError("openpi_uint8 image transport requires policy_type=pi05")
        if any(
            not math.isfinite(value) or value <= 0 for value in self.guided_late_action_tolerances.values()
        ):
            raise ValueError("guided_late_action_tolerances must contain finite positive values")
        if self.rtc_mode not in {"guided", "trained"}:
            raise ValueError("rtc_mode must be guided or trained")
        if self.rpc_retry_backoff < 0:
            raise ValueError("rpc_retry_backoff must be non-negative")
        if not math.isfinite(self.request_timeout_s) or self.request_timeout_s <= 0:
            raise ValueError("request_timeout_s must be finite and positive")


@dataclass
class _InterpolatedClientConfig(_RTCClientConfig):
    """RTC client settings plus official LeRobot action interpolation."""

    interpolation_multiplier: int = field(
        default=1,
        metadata={
            "help": (
                "Robot commands per policy action. Policy/RTC remain at fps; "
                "robot commands run at fps * interpolation_multiplier."
            )
        },
    )
    command_delta_warning_threshold: float = field(
        default=2.0,
        metadata={
            "help": (
                "Log an RTC COMMAND ANOMALY when any robot command component changes by at least "
                "this amount in one local command tick. Set to 0 to disable the delta check."
            )
        },
    )
    command_reversal_warning_threshold: float = field(
        default=0.5,
        metadata={
            "help": (
                "Log a direction reversal when consecutive command deltas on a component have "
                "opposite signs and both exceed this magnitude. Set to 0 to disable."
            )
        },
    )
    command_timing_warning_factor: float = field(
        default=1.5,
        metadata={
            "help": (
                "Log a command timing anomaly when dispatch spacing exceeds this multiple of the "
                "configured local command period."
            )
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.interpolation_multiplier < 1:
            raise ValueError(f"interpolation_multiplier must be >= 1, got {self.interpolation_multiplier}")
        if self.command_delta_warning_threshold < 0:
            raise ValueError("command_delta_warning_threshold must be non-negative")
        if self.command_reversal_warning_threshold < 0:
            raise ValueError("command_reversal_warning_threshold must be non-negative")
        if self.command_timing_warning_factor < 1:
            raise ValueError("command_timing_warning_factor must be >= 1")

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "interpolation_multiplier": self.interpolation_multiplier,
            "command_delta_warning_threshold": self.command_delta_warning_threshold,
            "command_reversal_warning_threshold": self.command_reversal_warning_threshold,
            "command_timing_warning_factor": self.command_timing_warning_factor,
        }


@dataclass
class RobotClientDeploymentConfig(_InterpolatedClientConfig):
    """Interpolated RTC settings plus reusable rollout reset."""

    rlt: RLTClientConfig = field(default_factory=RLTClientConfig)

    disable_proxy: bool = field(
        default=False,
        metadata={"help": "Clear HTTP/HTTPS/ALL/gRPC proxy variables in this process before connecting"},
    )
    startup_calibration_runs: int = field(
        default=3,
        metadata={"help": "Pi05 measured startup round trips after two excluded dry warmups; 0 disables"},
    )
    startup_calibration_timeout_s: float = field(
        default=600.0,
        metadata={"help": "Maximum wait per startup dry run, allowing first-use CUDA compilation"},
    )
    latency_history_ttl_s: float = field(
        default=300.0,
        metadata={"help": "Keep measured refill estimates across rollout reset for this many idle seconds"},
    )

    continuous_observation: bool = field(
        default=True,
        metadata={"help": "Continuously collect sensors into a latest-only cache during autonomous rollout"},
    )
    observation_capture_fps: float | None = field(
        default=None,
        metadata={
            "help": "Background observation rate; defaults to policy fps, independently of RPC latency"
        },
    )
    observation_max_age_s: float = field(
        default=0.1,
        metadata={"help": "Maximum cached sensor age at request selection; wait for fresh data when older"},
    )
    adaptive_rtt_trigger: bool = field(
        default=True,
        metadata={
            "help": (
                "Adapt the action-queue refill threshold from measured request-to-chunk latency. "
                "Besides retaining enough actions for the next RTT, keep the single-inference "
                "pipeline continuously occupied once the previous result returns. The configured "
                "chunk_size_threshold remains the minimum."
            )
        },
    )
    rtt_trigger_margin_steps: int = field(
        default=5,
        metadata={"help": ("Additional policy steps kept beyond the adaptive request-to-chunk RTT estimate")},
    )
    log_rtc_timing: bool = field(
        default=False,
        metadata={"help": "Collect and log per-request phase timings and image upload sizes at INFO"},
    )
    tracking_error_warning_threshold: float = field(
        default=2.0,
        metadata={
            "help": (
                "With debug_rtc_diagnostics, log observation/command tracking as a warning when a feature differs "
                "from the latest dispatched command by at least this amount. Set to 0 to keep "
                "tracking diagnostics at debug level only."
            )
        },
    )
    suppress_can_debug_logs: bool = field(
        default=True,
        metadata={
            "help": (
                "Raise python-can loggers to WARNING so raw CAN frames do not bury structured RTC "
                "splice, starvation, command, and timing diagnostics."
            )
        },
    )

    reset_pose: dict[str, float] | None = field(
        default=None,
        metadata={
            "help": (
                "Optional explicit safe reset pose keyed by robot action feature. "
                "When omitted, reset returns to the pose captured at client startup. "
                "Gripper positions are overridden when reset_open_gripper is enabled "
                "and reset_gripper_open_position is available."
            )
        },
    )
    reset_to_initial_position: bool = field(
        default=True,
        metadata={
            "help": (
                "Return to the startup pose on /reset. If false and reset_pose is unset, "
                "hold the current joint pose and verify measured position stability."
            )
        },
    )
    reset_open_gripper: bool = field(
        default=True,
        metadata={
            "help": (
                "Hold the measured gripper opening while returning the arm, then open it "
                "after arrival is verified. Requires reset_gripper_open_position. "
                "False restores the reset pose's gripper position."
            )
        },
    )
    reset_gripper_open_position: float | None = field(
        default=None,
        metadata={
            "help": (
                "Opening for every gripper_action_keys entry declared by the robot, in action units. "
                "None uses the reset pose's gripper position."
            )
        },
    )
    reset_duration_s: float = field(
        default=3.0,
        metadata={"help": "Seconds used to interpolate smoothly to the reset pose"},
    )
    reset_fps: int = field(
        default=50,
        metadata={"help": "Command frequency for the reset-pose interpolation"},
    )
    reset_verify_timeout_s: float = field(
        default=5.0, metadata={"help": "Maximum wait for measured reset-pose convergence after interpolation"}
    )
    reset_settle_s: float = field(
        default=0.1, metadata={"help": "Time measured positions must remain within the reset tolerances"}
    )
    reset_joint_tolerance: float = field(
        default=0.02, metadata={"help": "Reset tolerance in robot action units (radians for Piper joints)"}
    )
    reset_gripper_tolerance: float = field(
        default=0.001,
        metadata={
            "help": (
                "Reset gripper tolerance in robot action units (meters for Piper). "
                "With gripper release enabled, checked after opening, not while holding during arm return."
            )
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rlt.enabled:
            if self.policy_type != "pi05" or self.rtc_mode != "guided":
                raise ValueError("RLT deployment currently requires guided PI05")
            if self.rlt.budget_margin_s >= self.rlt.prefix_steps / self.fps:
                raise ValueError("RLT timing margin must be smaller than the committed prefix duration")
            if self.actions_per_chunk < self.rlt.execution_horizon + self.rlt.prefix_steps:
                raise ValueError("RLT actions_per_chunk must cover the window and its continuation prefix")
        if self.startup_calibration_runs < 0:
            raise ValueError("startup_calibration_runs must be non-negative")
        for name in ("startup_calibration_timeout_s", "latency_history_ttl_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.observation_capture_fps is not None and (
            not math.isfinite(self.observation_capture_fps) or self.observation_capture_fps <= 0
        ):
            raise ValueError("observation_capture_fps must be finite and positive")
        if not math.isfinite(self.observation_max_age_s) or self.observation_max_age_s <= 0:
            raise ValueError("observation_max_age_s must be finite and positive")
        if self.rtt_trigger_margin_steps < 0:
            raise ValueError(
                f"rtt_trigger_margin_steps must be non-negative, got {self.rtt_trigger_margin_steps}"
            )
        if self.tracking_error_warning_threshold < 0:
            raise ValueError("tracking_error_warning_threshold must be non-negative")
        if self.reset_gripper_open_position is not None:
            if not math.isfinite(self.reset_gripper_open_position):
                raise ValueError("reset_gripper_open_position must be finite")
            self.robot.validate_reset_gripper_open_position(self.reset_gripper_open_position)
        if self.reset_duration_s < 0:
            raise ValueError(f"reset_duration_s must be non-negative, got {self.reset_duration_s}")
        if self.reset_fps <= 0:
            raise ValueError(f"reset_fps must be positive, got {self.reset_fps}")
        for name in ("reset_verify_timeout_s", "reset_joint_tolerance", "reset_gripper_tolerance"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not math.isfinite(self.reset_settle_s)
            or not 0 <= self.reset_settle_s < self.reset_verify_timeout_s
        ):
            raise ValueError("reset_settle_s must be finite, non-negative and below reset_verify_timeout_s")

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "disable_proxy": self.disable_proxy,
            "startup_calibration_runs": self.startup_calibration_runs,
            "startup_calibration_timeout_s": self.startup_calibration_timeout_s,
            "latency_history_ttl_s": self.latency_history_ttl_s,
            "rtc_mode": self.rtc_mode,
            "trained": asdict(self.trained),
            "request_timeout_s": self.request_timeout_s,
            "resize_images_on_client": self.resize_images_on_client,
            "image_transport_mode": self.image_transport_mode,
            "debug_rtc_diagnostics": self.debug_rtc_diagnostics,
            "debug_visualize_queue_size": self.debug_visualize_queue_size,
            "adaptive_rtt_trigger": self.adaptive_rtt_trigger,
            "continuous_observation": self.continuous_observation,
            "observation_capture_fps": self.observation_capture_fps,
            "observation_max_age_s": self.observation_max_age_s,
            "rtt_trigger_margin_steps": self.rtt_trigger_margin_steps,
            "guided_late_action_tolerances": self.guided_late_action_tolerances,
            "log_rtc_timing": self.log_rtc_timing,
            "tracking_error_warning_threshold": self.tracking_error_warning_threshold,
            "suppress_can_debug_logs": self.suppress_can_debug_logs,
            "reset_pose": self.reset_pose,
            "reset_to_initial_position": self.reset_to_initial_position,
            "reset_open_gripper": self.reset_open_gripper,
            "reset_gripper_open_position": self.reset_gripper_open_position,
            "reset_duration_s": self.reset_duration_s,
            "reset_fps": self.reset_fps,
            "reset_verify_timeout_s": self.reset_verify_timeout_s,
            "reset_settle_s": self.reset_settle_s,
            "reset_joint_tolerance": self.reset_joint_tolerance,
            "reset_gripper_tolerance": self.reset_gripper_tolerance,
        }
