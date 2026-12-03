import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from gym_pybullet_drones.utils.enums import DroneModel
from src.mpc_controller import MPCController, DoubleIntegratorDynamics
import examples.rules.rules_hover as rules_hover

HORIZON = 20
DT = 0.1
TARGET_POS = np.array([1.0, 0.0, 1.0])

controller = MPCController(DroneModel.CF2X, horizon=HORIZON, dt=DT)
rules_hover.apply(controller, target_pos=TARGET_POS, horizon=HORIZON)
model = DoubleIntegratorDynamics(dt=DT)

x = np.zeros(6)
for i in range(100):
    t0 = time.time()
    controller.computeControl(DT, x[0:3], x[3:6])
    solve_time = time.time() - t0
    u0 = controller.u.value[:, 0]
    x = model.next_x(x, u0)
    assert np.all(np.abs(u0) <= controller.a_max + 1e-6)
    assert np.all(np.abs(x[3:6]) <= controller.v_max + 1e-6)
    if i % 10 == 0:
        print(f"step {i:3d}  pos {np.round(x[0:3], 3)}  vel {np.round(x[3:6], 3)}  solve {solve_time*1000:.1f} ms")