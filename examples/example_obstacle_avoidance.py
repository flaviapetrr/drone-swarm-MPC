"""example: one drone follows the global path and avoids a hidden wall with a hole.

Shows only what is needed to use the obstacle avoidance (rules/reference_tracking.py +
rules/corridor.py) in a PyBullet loop. For logging, options and plots see tries/obstacle_avoidance/run.py.
Several walls: pass a list of WallOpening instead of one. Other methods: replace the corridor.apply line by
    regions_miqp.apply(mpc, opening, R, L, world.bounds, detect=4.0, penalty=1e6,
                       solver=cvxpy.GUROBI, solver_options={"TimeLimit": 3.0})
with horizon=10, dt=0.3 in the controller (see config.py).

Run from the repo root:  uv run python examples/example_obstacle_avoidance.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics

from geometry.wall_geometry import WallOpening, x_range_of_boxes
from planning.trajectory import fit_trajectory
from rules import corridor, reference_tracking
from src.DRONE.drone_model import OurModel
from src.MPC.CASCADE.controller import CascadeController
from world_generation import world_config as cfg
from world_generation.obstacle_spawning import spawn_obstacle
from world_generation.scenes import WINDOW_HOLE_DY, WINDOW_HOLE_SIZE, WINDOW_HOLE_Z, corridor_window

# setup
FREQ = 240                  # [Hz] physics and control
R = cfg.R_DRONE + cfg.DELTA # [m] drone radius + margin
L = 0.8                     # [m] overlap between the corridor boxes

world, hidden = corridor_window() # known map and hidden wall pieces
traj, _ = fit_trajectory(world, world.via_points())  # global ref

# wall as a WallOpening: faces from the wall pieces, hole from the scene constants
x_front, x_back = x_range_of_boxes(hidden)
y_hole = world.via_points()[:, 1].mean() + WINDOW_HOLE_DY  # hole centre = corridor axis + offset
w, h = WINDOW_HOLE_SIZE
opening = WallOpening(x_front, x_back,
                      y_lo=y_hole - w / 2, y_hi=y_hole + w / 2,
                      z_lo=WINDOW_HOLE_Z - h / 2, z_hi=WINDOW_HOLE_Z + h / 2)

# simulator and controller
env = OurModel(drone_model=DroneModel.CF2X, num_drones=1,
               initial_xyzs=traj.pos(0).reshape(1, 3), initial_rpys=np.zeros((1, 3)),
               physics=Physics.PYB, pyb_freq=FREQ, ctrl_freq=FREQ,
               gui=True, obstacles=False, user_debug_gui=False)
mpc = CascadeController(DroneModel.CF2X, horizon=30, dt=0.1)

# obstacle avoidance:
# cost
# corridor
# before the first solve
reference_tracking.apply(mpc, traj, world.bounds)
corridor.apply(mpc, opening, R, L, world.bounds, aim_margin=R + 0.1, detect=4.0, goal=traj.pos(traj.T))

# loop
obs, _ = env.reset()
for obstacle in world.obstacles: # spawn after reset 
    spawn_obstacle(env.CLIENT, obstacle)
for obstacle in hidden:
    spawn_obstacle(env.CLIENT, obstacle, [0.85, 0.1, 0.1, 1.0])

action = np.zeros((1, 4))
for i in range(int((traj.T + 5.0) * FREQ)):
    t = i * env.CTRL_TIMESTEP
    mpc.ref_time = t # tells reference_tracking.py the current time
    action[0, :], _, _ = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0], i,
                                                     target_pos=traj.pos(t))
    obs, _, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        break

print("final position", np.round(obs[0][0:3], 2), " goal", np.round(traj.pos(traj.T), 2))
env.close()
