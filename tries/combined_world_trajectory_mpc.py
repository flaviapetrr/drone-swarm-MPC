"""Combined test: world + planned trajectory + MPC (one drone).

--mpc cascade (default, team choice): MPC on a double integrator + inner PID.
--mpc full: Matteo's full (soft) MPC.

The world of a seed is spawned in PyBullet, the drone starts at the trajectory start (the
start via point, in the air) and at every control step the MPC gets one target position,
traj.pos(t + lookahead), from the saved trajectory (position-only reference).

Run from the repo root:
    python tries/combined_world_trajectory_mpc.py [--seed 0] [--target-rule basic_target]
                                                  [--lookahead 0.0] [--no-gui] [--record]
--record saves an MP4 of the GUI window in results/ (needs the GUI and ffmpeg in PATH; it is a
screen capture, so keep the window visible).
The trajectory file is made once with
    python -m planning.trajectory --seed 0 --save planning/trajectories/seed_0.npz
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pybullet as p

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

from planning.trajectory import Trajectory
from rules.basic_target import apply as apply_basic_target
from rules.end_position_velocity_target import apply as apply_position_velocity_target
from rules.soft_angle import apply as apply_soft_angle
from rules.trajectory_position_velocity_target import apply as apply_trajectory_target
from src.DRONE.drone_model import OurModel
from src.MPC.CASCADE.controller import CascadeController
from src.MPC.FULL.controller import FullMPCController
from world_generation.obstacle_spawning import spawn_world

# --- parameters -------------------------------------------------------------
DRONE = DroneModel.CF2X
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 24          # MPC rate
MPC_DT = 1.0 / CONTROL_FREQ_HZ
STEPS_PER_MPC = SIMULATION_FREQ_HZ // CONTROL_FREQ_HZ   # env steps per MPC solve (10)
MPC_HORIZON = 15              # full MPC
CASCADE_HORIZON = 30          # cascade MPC: 30 steps of CASCADE_DT = 3 s preview
CASCADE_DT = 0.1              # [s] cascade MPC step (as in examples/example_cascade.py)
END_MARGIN_SEC = 5.0          # [s] keep flying after the trajectory end (target fixed on the goal)
REF_DRAW_DT = 0.2             # [s] spacing of the drawn reference points
REF_COLOR = [0.0, 0.7, 0.0]   # green reference
PRED_COLOR = [1.0, 0.0, 0.0]  # red MPC prediction
CAM_DISTANCE = 3.0           # [m] initial chase-camera distance (mouse zoom changes it)
CAM_PITCH = -35.0             # [deg] initial pitch (looking down, mouse changes it)
CAM_YAW_TAU = 1.0             # [s] time constant of the camera yaw filter (larger = calmer)
CAM_V_MIN = 0.2               # [m/s] below this reference speed the heading is not updated
RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
VIDEO_FILE = "combined_{mpc}_seed{seed}_la{lookahead}_{stamp}.mp4"   # in results/, NO spaces
WINDOW_SIZE = (1280, 720)     # [px] GUI window = video size; bigger gets shrunk by Windows
VIDEO_FPS = 30
PYBULLET_WINDOW_TITLE = "Bullet Physics ExampleBrowser using OpenGL3+ [btgl] Release build"

TARGET_RULES = {
    "basic_target": apply_basic_target,
    "position_velocity_target": apply_position_velocity_target,
    "trajectory_target": apply_trajectory_target,
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Simulate one drone tracking a planned trajectory through a generated world.")
    trajectory = parser.add_argument_group("World and trajectory")
    trajectory.add_argument("--seed", type=int, default=0, help="world seed (default: 0)")
    trajectory.add_argument("--traj", default=None,
                            help="trajectory file (defaults to the seed-specific file)")
    trajectory.add_argument("--lookahead", type=float, default=0.0,
                            help="target time offset in seconds (default: 0)")

    controller = parser.add_argument_group("Controller")
    controller.add_argument("--mpc", choices=["cascade", "full"], default="cascade",
                            help="MPC controller (default: cascade)")
    controller.add_argument("--target-rule", choices=TARGET_RULES, default="basic_target",
                            help="target objective rule (default: basic_target)")

    display = parser.add_argument_group("Display and recording")
    display.add_argument("--no-gui", action="store_true", help="disable the PyBullet GUI")
    display.add_argument("--record", action="store_true",
                         help="save a GUI MP4 in results/ (requires ffmpeg)")
    return parser


def apply_target_rule(ctrl, target_rule, bounds):
    """Apply the selected target rule using the world's [low, high] position bounds."""
    low, high = bounds
    TARGET_RULES[target_rule](ctrl, low=low, high=high)


def draw_reference(client, traj):
    """Green polyline of the whole reference trajectory (debug lines, GUI only)."""
    _, pts = traj.sample_positions(REF_DRAW_DT)
    for a, b in zip(pts[:-1], pts[1:]):
        p.addUserDebugLine(a, b, REF_COLOR, lineWidth=2, physicsClientId=client)


def draw_prediction(client, positions, item_ids, color=PRED_COLOR, point_size=3):
    """Draw MPC predicted positions (3, horizon + 1), replacing the old points."""
    for item_id in item_ids:
        p.removeUserDebugItem(item_id, physicsClientId=client)
    item_ids.clear()
    pts = positions.T.tolist()
    item_ids.append(p.addUserDebugPoints(pts, [color] * len(pts), pointSize=point_size,
                                         physicsClientId=client))


class ChaseCamera:
    """GUI camera behind the drone, looking along the reference direction of travel.

    The heading comes from the reference velocity traj.vel(t) (smooth, unlike the measured
    one) and the camera yaw follows it through a first-order low-pass filter (CAM_YAW_TAU),
    so it turns calmly in tight bends. Where the reference speed is below CAM_V_MIN (start,
    goal, stops) the heading is undefined and the last yaw is kept. Mouse zoom and pitch
    still work; the yaw is set by the camera.
    PyBullet convention: yaw -90 deg looks along +x, 0 deg along +y, so yaw = heading - 90.
    """

    def __init__(self, client, traj, dt):
        self.client, self.traj = client, traj
        self.alpha = dt / (CAM_YAW_TAU + dt)   # discrete low-pass gain
        # initial yaw: first reference direction with a defined heading
        _, _, v, _ = traj.sample(dt)
        moving = np.linalg.norm(v[:, :2], axis=1) > CAM_V_MIN
        v0 = v[np.argmax(moving)] if moving.any() else np.array([1.0, 0.0, 0.0])
        self.yaw = self._yaw_of(v0)

    @staticmethod
    def _yaw_of(v):
        return np.degrees(np.arctan2(v[1], v[0])) - 90.0

    def update(self, t, target):
        v = self.traj.vel(t)
        if np.linalg.norm(v[:2]) > CAM_V_MIN:
            err = (self._yaw_of(v) - self.yaw + 180.0) % 360.0 - 180.0   # wrap to [-180, 180)
            self.yaw += self.alpha * err
        pitch, dist = p.getDebugVisualizerCamera(physicsClientId=self.client)[9:11]
        p.resetDebugVisualizerCamera(cameraDistance=dist, cameraYaw=self.yaw,
                                     cameraPitch=pitch, cameraTargetPosition=target,
                                     physicsClientId=self.client)


class WindowRecorder:
    """MP4 screen capture of the PyBullet GUI window with ffmpeg (gdigrab, Windows only).

    PyBullet's own recorder (STATE_LOGGING_VIDEO_MP4) gave corrupted videos here (green
    blocks, swapped colours, missing frames), so ffmpeg grabs the window from the screen
    instead: what you see is what you get, debug lines included. The capture is cropped to
    the window's top-left width x height (with display scaling gdigrab reports a bigger
    window rectangle). The window must stay visible on screen (not covered or minimized).
    """

    def __init__(self, client, path, fps=VIDEO_FPS):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)  # hide panels
        w, h = window_size(client)
        w, h = w - w % 2, h - h % 2   # H.264 / yuv420p need even sizes
        self.size = (w, h)
        # argument list, no shell: the path with spaces is passed as one argument
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-f", "gdigrab", "-framerate", str(fps), "-draw_mouse", "0",
             "-i", f"title={PYBULLET_WINDOW_TITLE}",
             "-vf", f"crop={w}:{h}:0:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)

    def stop(self):
        """Ask ffmpeg to finish ('q') so the MP4 is finalized."""
        if self.proc.poll() is None:
            self.proc.communicate(b"q", timeout=30)


@contextmanager
def gui_window_size(width, height):
    """Open the PyBullet GUI window at width x height inside this block.

    BaseAviary calls p.connect(p.GUI) with no options, so the window size cannot be passed
    to the env: p.connect is wrapped here to add --width/--height to GUI connections, and
    restored at the end of the block.
    """
    original = p.connect

    def connect(method, *args, **kwargs):
        if method == p.GUI and not args and "options" not in kwargs:
            kwargs["options"] = f"--width={width} --height={height}"
        return original(method, *args, **kwargs)

    p.connect = connect
    try:
        yield
    finally:
        p.connect = original


def window_size(client):
    """Current GUI window size (width, height) in pixels."""
    return tuple(p.getDebugVisualizerCamera(physicsClientId=client)[0:2])


def obstacle_contacts(env):
    """Number of non-floor contact points involving any drone."""
    return sum(
        1
        for drone_id in env.DRONE_IDS
        for contact in p.getContactPoints(bodyA=drone_id, physicsClientId=env.CLIENT)
        if env.PLANE_ID not in contact[1:3]
    )


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.record and args.no_gui:
        print("WARNING: video recording needs the GUI; --no-gui given, no video.")
        args.record = False
    if args.record and shutil.which("ffmpeg") is None:
        print("WARNING: ffmpeg not found in PATH, no video.")
        args.record = False

    traj_path = args.traj or os.path.join("planning", "trajectories", f"seed_{args.seed}.npz")
    traj = Trajectory.load(traj_path)
    print(f"trajectory {traj_path}: T = {traj.T:.1f} s, controller: {args.mpc} MPC, "
          f"lookahead {args.lookahead} s")

    with gui_window_size(*WINDOW_SIZE):
        env = OurModel(drone_model=DRONE,
                       num_drones=1,
                       initial_xyzs=traj.pos(0).reshape(1, 3),   # spawn at the trajectory start
                       initial_rpys=np.zeros((1, 3)),
                       physics=Physics.PYB,
                       pyb_freq=SIMULATION_FREQ_HZ,
                       ctrl_freq=SIMULATION_FREQ_HZ,   # env steps at the physics rate (smooth GUI)
                       gui=not args.no_gui,
                       obstacles=False,
                       user_debug_gui=False)

    if args.mpc == "cascade":
        # MPC on a double integrator every CASCADE_DT, inner DSLPID at every env step
        mpc = CascadeController(DRONE, horizon=CASCADE_HORIZON, dt=CASCADE_DT)
    else:
        mpc = FullMPCController(DRONE,
                                horizon=MPC_HORIZON,
                                dt=MPC_DT,   # the MPC still runs at CONTROL_FREQ_HZ
                                min_rpm=0.0,
                                max_rpm=env.MAX_RPM,
                                hover_rpm=env.HOVER_RPM)

    errors, solve_times, n_contacts = [], [], 0
    recorder = None
    try:
        obs, _ = env.reset()
        # reset() wipes the simulation: spawn the world after it
        world = spawn_world(args.seed, env.CLIENT, draw=env.GUI)
        apply_target_rule(mpc, args.target_rule, world.bounds)
        if args.mpc == "full":
            apply_soft_angle(mpc)   # needs the attitude state: the cascade MPC has none
        if env.GUI:
            draw_reference(env.CLIENT, traj)
            camera = ChaseCamera(env.CLIENT, traj, env.CTRL_TIMESTEP)
            p.resetDebugVisualizerCamera(cameraDistance=CAM_DISTANCE, cameraYaw=camera.yaw,
                                         cameraPitch=CAM_PITCH,
                                         cameraTargetPosition=obs[0][0:3],
                                         physicsClientId=env.CLIENT)
        if args.record:
            video_name = VIDEO_FILE.format(mpc=args.mpc, seed=args.seed, lookahead=args.lookahead,
                                           stamp=datetime.now().strftime("%Y%m%d_%H%M%S"))
            video_path = os.path.join(RESULTS_DIR, video_name)
            recorder = WindowRecorder(env.CLIENT, video_path)
            print(f"recording video ({recorder.size[0]}x{recorder.size[1]}, {VIDEO_FPS} fps): "
                  f"{video_path}  -- keep the window visible")

        action = np.zeros((1, 4))
        pred_ids = []
        n_steps = int((traj.T + END_MARGIN_SEC) * SIMULATION_FREQ_HZ)
        start = time.time()
        # The env steps at the physics rate (one physics step per env.step(), so the GUI,
        # the camera and sync move smoothly).
        # full: the MPC runs every STEPS_PER_MPC steps and its command is held in between,
        #   which is exactly what a 24 Hz env would do.
        # cascade: the controller is called at every step; it solves its MPC every
        #   CASCADE_DT / CTRL_TIMESTEP = 24 steps (exactly 0.1 s at 240 Hz) and runs the
        #   inner PID at every step on the interpolated MPC prediction.
        for i in range(n_steps):
            t = i * env.CTRL_TIMESTEP
            target = traj.pos(t + args.lookahead)
            """

            ADD TARGET VELOCITY HERE
            Change all calls to mpc.computeControlFromState to include the target velocity as well.
            mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i, target_pos=target, target_vel=...)

            """
            mpc_solved = False
            if args.mpc == "cascade":
                action[0, :], _, _ = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i,
                                                                 target_pos=target)
                mpc_solved = i % mpc._pid_steps_per_mpc == 0
                prediction = mpc._x_pred[0:3, :]
            elif i % STEPS_PER_MPC == 0:
                # Pass in the full reference trajectory for the next MPC_HORIZON steps, not just the target
                ts = t + MPC_DT * np.arange(MPC_HORIZON + 1)

                # In the controller computeControlFromState, pass the full reference trajectory
                # The rules will differentiate between full reference trajectory and final-step target tracking.
                action[0, :] = mpc.computeControlFromState(
                    MPC_DT, obs[0], target_pos=traj.pos(ts).T, target_vel=traj.vel(ts).T)
                
                mpc_solved = True
                prediction = mpc.predicted_positions
            if mpc_solved:
                stats = getattr(mpc.problem, "solver_stats", None)
                if stats is not None and stats.solve_time is not None:
                    solve_times.append(stats.solve_time)
                if env.GUI:
                    draw_prediction(env.CLIENT, prediction, pred_ids)

            obs, _, terminated, truncated, _ = env.step(action)
            # tracking error against where the drone should be now (not the lookahead target)
            errors.append(np.linalg.norm(obs[0][0:3] - traj.pos(t + env.CTRL_TIMESTEP)))
            n_contacts += obstacle_contacts(env) > 0

            if env.GUI:
                camera.update(t, obs[0][0:3])
                sync(i, start, env.CTRL_TIMESTEP)
            if terminated or truncated:
                break
    finally:
        if recorder is not None:
            recorder.stop()   # finalize the MP4 before the window closes
        env.close()

    if errors:
        goal = traj.pos(traj.T)
        print(f"tracking error: mean {np.mean(errors):.3f} m, max {np.max(errors):.3f} m, "
              f"final distance to goal {np.linalg.norm(obs[0][0:3] - goal):.3f} m")
        print(f"physics steps with obstacle contact: {n_contacts}/{len(errors)}")
    if solve_times:
        print(f"OSQP solve: mean {1000 * np.mean(solve_times):.1f} ms, "
              f"max {1000 * np.max(solve_times):.1f} ms")
