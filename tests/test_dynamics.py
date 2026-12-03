import numpy as np
from src.mpc_controller import DoubleIntegratorDynamics

#timestep
dt = 0.1 # sec

model = DoubleIntegratorDynamics(dt=0.1)

#test 1
x = np.array([0, 0, 0, 1, 0, 0])
u = np.zeros(3)
x_next = model.next_x(x, u)
assert np.allclose(x_next, [dt, 0, 0, 1, 0, 0])

#test 2
x = np.array([0, 0, 0, 0, 0, 0])
u = np.array([0, 0, 1])
x_next = model.next_x(x, u)

assert np.allclose(x_next, [0, 0, 0.5 * dt**2, 0, 0, dt])

#test 3
x = np.array([0, 0, 0, 0, 0, 0])
u = np.array([0, 0, 1])
n = 100 # number of timesteps
for dn in range(n):
    x_next = model.next_x(x, u)
    x = x_next
print(x)

assert np.allclose(x_next, [0, 0, 0.5 * (n*dt)**2, 0, 0, n*dt])