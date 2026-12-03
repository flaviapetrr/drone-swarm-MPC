import os
import sys
import time
import numpy as np

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync
from gym_pybullet_drones.utils.Logger import Logger

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.DRONE.drone_model import OurModel

DRONE = DroneModel.CF2X
NUM_DRONES = 1
SIMULATION_FREQ_HZ = 240
CONTROL_FREQ_HZ = 48
DURATION_SEC = 10

initial_xyzs = np.array([[0.0, 0.0, 0.1]])
initial_rpys = np.zeros((NUM_DRONES, 3))


def reference(t):
    """Return (target_pos, target_vel) at time t. Edit this to run the tests."""
    # static
    # pos = np.array([0.0, 0.0, 1.0])
    # vel = np.zeros(3)
    # if t > 3.0:
    #     pos = np.array([2.0, 0.0, 1.0])
    # moving
    pos = np.array([0.5 * t, 0.0, 1.0])
    vel = np.array([0.0, 0.0, 0.0])
    return pos, vel


env = OurModel(
    drone_model=DRONE,
    num_drones=NUM_DRONES,
    initial_xyzs=initial_xyzs,
    initial_rpys=initial_rpys,
    physics=Physics.PYB,
    pyb_freq=SIMULATION_FREQ_HZ,
    ctrl_freq=CONTROL_FREQ_HZ,
    gui=True,
    record=False,
    output_folder="results",
    obstacles=False,
    user_debug_gui=False,
)

controller = DSLPIDControl(drone_model=DRONE)

logger = Logger(
    logging_freq_hz=env.CTRL_FREQ,
    num_drones=NUM_DRONES,
    output_folder="results",
)

errors = []
try:
    obs, info = env.reset()
    time.sleep(1)
    action = np.zeros((NUM_DRONES, 4))
    start = time.time()

    for i in range(DURATION_SEC * env.CTRL_FREQ):
        t = i / env.CTRL_FREQ
        target_pos, target_vel = reference(t)

        # rpm, position error, yaw error
        action[0, :], _, _ = controller.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=obs[0],
            target_pos=target_pos,
            target_vel=target_vel,
        )

        obs, reward, terminated, truncated, info = env.step(action)

        errors.append(np.linalg.norm(obs[0][0:3] - target_pos))
        logger.log(drone=0, timestamp=t, state=obs[0])

        env.render()
        if env.GUI:
            sync(i, start, env.CTRL_TIMESTEP)
        if terminated or truncated:
            break
finally:
    env.close()
    print(f"mean tracking error: {np.mean(errors):.3f} m, max: {np.max(errors):.3f} m")
    logger.save_as_csv("pid")
