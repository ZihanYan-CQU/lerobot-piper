"""Serve Dobot's original USD articulation in an Isaac Sim 5.0 physics-only Kit experience."""

import argparse
import json
import math
import os
import signal
import socketserver
import time
import traceback
from importlib.util import find_spec
from pathlib import Path

import numpy as np

# Calibrated on the pinned USD joint frames in the table's world coordinates.
# Native master angle = zero + sign * follower-space angle, on each side, J1..J6.
# The fifth-axis offsets bring the master wrist's sixth axis into the follower's direction.
MASTER_SIGN = np.array([[-1, 1, -1, -1, 1, 1], [1, 1, 1, -1, -1, 1]])
MASTER_ZERO = np.zeros((2, 6))
MASTER_ZERO[:, 4] = [math.pi / 2, -math.pi / 2]


class DobotScene:
    def __init__(self, path):
        import omni.physics.tensors as tensors
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema, Usd, UsdPhysics, UsdUtils

        self.stage = Usd.Stage.Open(str(path.resolve()))
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        (root,) = (p for p in self.stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        (scene,) = (p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene))
        articulation = PhysxSchema.PhysxArticulationAPI.Apply(root)
        articulation.CreateEnabledSelfCollisionsAttr(True)
        articulation.CreateSolverPositionIterationCountAttr(4)
        articulation.CreateSolverVelocityIterationCountAttr(4)
        physics_scene = PhysxSchema.PhysxSceneAPI.Apply(scene)
        physics_scene.CreateEnableGPUDynamicsAttr(False)
        self.dt = 1.0 / physics_scene.GetTimeStepsPerSecondAttr().Get()
        self.time = 0.0
        self.physics = get_physx_simulation_interface()
        cache = UsdUtils.StageCache.Get()
        self.stage_id = cache.Insert(self.stage)
        self.physics.attach_stage(self.stage_id.ToLongInt())
        self.step()
        self.sim_view = tensors.create_simulation_view("numpy", self.stage_id.ToLongInt())
        # PhysX indexes this fixed-base articulation by its root rigid body.
        (body,) = UsdPhysics.Joint(root).GetBody1Rel().GetTargets()
        self.view = view = self.sim_view.create_articulation_view(str(body))
        if view.count != 1:
            raise RuntimeError(f"Expected one Dobot articulation at {body}")
        names = list(view.shared_metatype.dof_names)
        self.indices = [[names.index(f"J{side}_{j}") for j in range(1, 9)] for side in (1, 2)]
        self.hand_indices = [[names.index(f"J{side}_{j}") for j in range(1, 7)] for side in (3, 4)]
        # The vendor USD has six axes per master and no master finger joint.
        self.hand_openings = [1.0, 1.0]
        self.hand_feedback_active = False
        self.env = np.array([0], dtype=np.uint32)
        self.limits = view.get_dof_limits()[0].copy()
        # Dobot XTRAINER_FOLLOWER_CFG implicit drives, in the articulation's native units.
        stiffness = view.get_dof_stiffnesses().copy()
        damping = view.get_dof_dampings().copy()
        force = view.get_dof_max_forces().copy()
        speed = view.get_dof_max_velocities().copy()
        for indices in self.indices:
            stiffness[0, indices] = [800] * 3 + [200] * 3 + [400] * 2
            damping[0, indices] = [80] * 3 + [20] * 3 + [40] * 2
            force[0, indices] = [200] * 6 + [50] * 2
            speed[0, indices] = [10] * 6 + [1] * 2
        # The virtual operator moves the two master articulations through separate drives.
        # The hand targets are owned by the operator or by the active position-feedback controller.
        for indices in self.hand_indices:
            stiffness[0, indices] = 250.0
            damping[0, indices] = 25.0
        view.set_dof_stiffnesses(stiffness, self.env)
        view.set_dof_dampings(damping, self.env)
        view.set_dof_max_forces(force, self.env)
        view.set_dof_max_velocities(speed, self.env)
        self.targets = view.get_dof_position_targets().copy()
        home = [0.0] * 6 + [1.0]
        self.send(home * 2)
        self.set_hands([(0, home), (1, home)])

    def step(self):
        self.physics.simulate(self.dt, self.time)
        self.physics.fetch_results()
        self.time += self.dt

    def project(self, positions):
        result = []
        for axes in self.indices:
            result.extend(float(positions[i]) for i in axes[:6])
            a, b = axes[6:]
            closure = (positions[a] / self.limits[a, 0] + positions[b] / self.limits[b, 1]) / 2
            result.append(float(np.clip(1 - closure, 0, 1)))
        return result

    def observe(self):
        return self.project(self.view.get_dof_positions()[0])

    def read_hands(self, positions):
        result = []
        for side, axes in enumerate(self.hand_indices):
            result.extend(((positions[axes] - MASTER_ZERO[side]) * MASTER_SIGN[side]).tolist())
            result.append(self.hand_openings[side])
        return result

    def set_hands(self, updates):
        # Validate the whole bimanual sample before either hand receives a command.
        commands = []
        for side, pose in updates:
            if len(pose) != 7 or not all(map(math.isfinite, pose)) or not 0 <= pose[-1] <= 1:
                raise ValueError("Expected six radians and a normalized gripper opening")
            native = MASTER_ZERO[side] + MASTER_SIGN[side] * pose[:6]
            axes = self.hand_indices[side]
            if np.any(native < self.limits[axes, 0]) or np.any(native > self.limits[axes, 1]):
                raise ValueError("Target outside Dobot master joint limits")
            commands.append((side, native, pose[-1]))
        for side, native, opening in commands:
            self.targets[0, self.hand_indices[side]] = native
            self.hand_openings[side] = opening
        self.view.set_dof_position_targets(self.targets, self.env)

    def send(self, target):
        if len(target) != 14 or not all(map(math.isfinite, target)):
            raise ValueError("Expected fourteen finite targets")
        for offset, axes in zip((0, 7), self.indices, strict=True):
            for i, axis in enumerate(axes[:6]):
                self.targets[0, axis] = np.clip(target[offset + i], *self.limits[axis])
            closure = 1 - np.clip(target[offset + 6], 0, 1)
            a, b = axes[6:]
            self.targets[0, a] = closure * self.limits[a, 0]
            self.targets[0, b] = closure * self.limits[b, 1]
        self.view.set_dof_position_targets(self.targets, self.env)
        return self.project(self.targets[0])

    def dispatch(self, request):
        method = request["method"]
        if method == "observe":
            return self.observe()
        if method == "send":
            return self.send(request["target"])
        if method == "leader":
            return self.read_hands(self.view.get_dof_positions()[0])
        if method == "hand_control":
            active = request["active"]
            if not isinstance(active, bool):
                raise ValueError("Expected boolean hand control mode")
            if active != self.hand_feedback_active:
                # Latch the current physical pose on both transitions, including an interrupted move.
                positions = self.view.get_dof_positions()[0]
                for axes in self.hand_indices:
                    self.targets[0, axes] = positions[axes]
                self.view.set_dof_position_targets(self.targets, self.env)
                self.hand_feedback_active = active
            return active
        if method == "hand_feedback":
            if not self.hand_feedback_active:
                raise ValueError("Position feedback is inactive")
            pose = list(map(float, request["pose"]))
            self.set_hands([(0, pose[:7]), (1, pose[7:])])
            return pose
        if method == "set_hand":
            if self.hand_feedback_active:
                raise ValueError("Pause autonomous hand feedback before moving a master manually")
            side = ("left", "right").index(request["side"])
            pose = list(map(float, request["pose"]))
            self.set_hands([(side, pose)])
            return pose
        if method == "frame":
            # All readings come from the same completed PhysX step.
            positions = self.view.get_dof_positions()[0]
            return {
                "time": self.time,
                "links": self.view.get_link_transforms()[0].tolist(),
                "follower": self.project(positions),
                "hands": self.read_hands(positions),
                "following": self.hand_feedback_active,
            }
        if method == "info":
            meta = self.view.shared_metatype
            return {
                "time": self.time,
                "dofs": list(meta.dof_names),
                "links": list(meta.link_names),
                "dt": self.dt,
            }
        raise ValueError(f"Unknown request: {method!r}")

    def close(self):
        from pxr import UsdUtils

        self.view = self.sim_view = None
        self.physics.detach_stage()
        UsdUtils.StageCache.Get().Erase(self.stage_id)
        self.stage = self.physics = None


class RequestHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(1)
        try:
            result = self.server.scene.dispatch(json.loads(self.rfile.readline(65536)))
            reply = json.dumps({"result": result}, allow_nan=False)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            reply = json.dumps({"error": str(exc)})
        self.wfile.write(reply.encode() + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=Path("outputs/xtrainer/assets/x_trainer.usd"))
    parser.add_argument("--socket", type=Path, required=True)
    args = parser.parse_args()
    if not args.asset.is_file():
        parser.error("Missing Dobot USD. Run examples/xtrainer/prepare_sim.py first.")
    from omni import kit_app
    from omni.kit.app import get_app

    isaac_root = Path(next(iter(find_spec("isaacsim").submodule_search_locations)))
    kit = kit_app.KitApp()
    kit.startup(
        [
            str(Path(__file__).with_name("physics.kit").resolve()),
            "--no-window",
            "--ext-folder",
            str(isaac_root / "exts"),
            "--ext-folder",
            str(isaac_root / "extscache"),
        ]
    )
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    exit_code = 0
    try:
        scene = DobotScene(args.asset)
        try:
            with socketserver.UnixStreamServer(str(args.socket), RequestHandler) as server:
                os.chmod(args.socket, 0o600)
                try:
                    server.scene = scene
                    print(f"Dobot X-Trainer ready on {args.socket}", flush=True)
                    next_step = time.monotonic()
                    while kit.is_running():
                        now = time.monotonic()
                        if now >= next_step:
                            scene.step()
                            next_step = max(next_step + scene.dt, now)
                        server.timeout = max(0, next_step - time.monotonic())
                        server.handle_request()
                finally:
                    args.socket.unlink(missing_ok=True)
        finally:
            scene.close()
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        get_app().post_quit(exit_code)
        kit.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
