import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger
from src.drone_model import OurModel
from src.mpc_controller import MPCController
import examples.rules.rules_hover as rules_hover

DRONE = DroneModel.CF2X
NUM_DRONES = 1
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 48
DURATION_SEC = 10
TARGET_POS = np.array([6.0, 0.0, 1.0])
HORIZON = 15
MPC_DT = 0.1
POS_MIN = np.array([-20.0, -10.0, -20.0])
POS_MAX = np.array([20.0, 10.0, 20.0])
POS_WEIGHT = 1.0
VEL_WEIGHT = 1.0
INPUT_WEIGHT = 0.2

initial_xyzs = np.array([[0.0, 0.0, 0.1]])
initial_rpys = np.zeros((NUM_DRONES, 3))

env = OurModel(
    drone_model=DRONE,
    num_drones=NUM_DRONES,
    initial_xyzs=initial_xyzs,
    initial_rpys=initial_rpys,
    physics=Physics.PYB,
    pyb_freq=SIMULATION_FREQ_HZ,
    ctrl_freq=CONTROL_FREQ_HZ,
    gui=True,
    record=True,
    output_folder="results",
    obstacles=False,
    user_debug_gui=False,
)

pid = DSLPIDControl(drone_model=DRONE)
mpc = MPCController(DRONE, horizon=HORIZON, dt=MPC_DT)

rules_hover.apply(
    mpc,
    target_pos=TARGET_POS,
    horizon=HORIZON,
    pos_min=POS_MIN,
    pos_max=POS_MAX,
    pos_weight=POS_WEIGHT,
    vel_weight=VEL_WEIGHT,
    input_weight=INPUT_WEIGHT,
)

logger = Logger(
    logging_freq_hz=env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder="results",
)

errors = []
solve_times = []
try:
    obs, info = env.reset()
    time.sleep(1)
    action = np.zeros((NUM_DRONES, 4))
    start = time.time()

    mpc_steps = max(1, round(mpc.dt / env.CTRL_TIMESTEP))

    for i in range(DURATION_SEC * env.CTRL_FREQ):
        t = i / env.CTRL_FREQ
        substep = i % mpc_steps

        if substep == 0:
            t0 = time.time()
            x_pred = mpc.computeControlFromState(env.CTRL_TIMESTEP, obs[0])
            solve_times.append(time.time() - t0)

        alpha = (substep + 1) / mpc_steps
        target_pos = (1.0 - alpha) * x_pred[0:3, 0] + alpha * x_pred[0:3, 1]
        target_vel = (1.0 - alpha) * x_pred[3:6, 0] + alpha * x_pred[3:6, 1]

        action[0, :], _, _ = pid.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=obs[0],
            target_pos=target_pos,
            target_vel=target_vel,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        errors.append(np.linalg.norm(obs[0][0:3] - TARGET_POS))
        logger.log(drone=0, timestamp=t, state=obs[0])

        env.render()
        if env.GUI:
            sync(i, start, env.CTRL_TIMESTEP)
        if terminated or truncated:
            break
finally:
    env.close()
    if errors:
        print(f"final error: {errors[-1]:.3f} m, max error: {np.max(errors):.3f} m")
        print(f"mean solve time: {1000 * np.mean(solve_times):.1f} ms, max: {1000 * np.max(solve_times):.1f} ms")
    logger.save()
    logger.save_as_csv("mpc_pid")