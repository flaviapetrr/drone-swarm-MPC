"""ALL settings of the obstacle-avoidance tests, in one place.

run.py reads this file. Change a number here, then run:
    uv run python tries/obstacle_avoidance/run.py --method corridor     # or regions, bigm, none
Only the method, the number of walls, the scene and the GUI can also be set on the command line.
Every run is saved in results/ together with these settings.
"""

from world_generation import world_config as cfg

R = cfg.R_DRONE + cfg.DELTA   # [m] drone radius + safety margin (0.215): the drone centre keeps this far from walls

# ---- scene: hidden walls with an opening ----------------------------------------------------
SCENE = "window"      # "window" (hole in the wall) or "slot" (open over the full height)
WALLS = 1             # number of hidden walls
SPACING = 6.0         # [m] distance between the walls (at least about 2 (R + L) + thickness = 2.1 m)
HOLE_DY = 0.7         # [m] hole centre offset from the corridor axis (+y = left); wall k uses (-1)^k * HOLE_DY
HOLE_Z = 2.0          # [m] hole centre altitude
DETECT = 4.0          # [m] the MPC only sees a wall when its front is this close (Crazyflie Multi-ranger: 4 m)

# ---- MPC and cost (all methods) -------------------------------------------------------------
MPC = "cascade"       # "cascade" (position MPC + PID) or "full" (12-state MPC; corridor and none only)
COST = "reference"    # "reference": follow the trajectory at every step (rules/reference_tracking.py)
                      # "point": one target point (rules/world_target.py, the team's cost)
LOOKAHEAD = 0.0       # [s] the reference is read at t + LOOKAHEAD

# ---- method "corridor": safe boxes + guidance (QP, OSQP) ------------- rules/corridor.py ------
CORRIDOR = dict(
    horizon=30,           # MPC steps
    dt=0.1,               # [s] MPC step
    L=0.8,                # [m] overlap between the boxes (>= braking distance v^2 / 2a = 0.67)
    penalty=1e2,          # price of the slack (bending a box limit)
    approach=5.0,         # [m] the guidance fades in over this distance before the opening
    leave=5.0,            # [m] and out over this one after it
    aim_margin=R + 0.1,   # [m] aim at least this far from the edges of the opening (0.5 = its centre)
)

# ---- method "regions": the MPC chooses the region (MIQP) -------- rules/regions_miqp.py ------
REGIONS = dict(
    horizon=10,           # MPC steps (10 x 0.3 s = 3 s ahead, as the corridor)
    dt=0.3,               # [s] MPC step
    L=0.8,                # [m] overlap between the regions
    penalty=1e6,          # price of the slack: must be large, or cutting through the wall is cheaper
    solver="gurobi",      # "gurobi" (needs a license) or "scip" (free, much slower)
    time_limit=3.0,       # [s] the solver stops after this, per solve
)

# ---- method "bigm": one yes/no per obstacle face (MIQP) -------------- rules/bigm.py ---------
BIGM = dict(
    horizon=10,
    dt=0.3,
    penalty=1e6,
    solver="gurobi",
    time_limit=3.0,
    block=1,              # steps that share one yes/no choice (1 = a choice at every step)
)

# ---- method "none": no wall rule (the drone hits the wall) ----------------------------------
NONE = dict(horizon=30, dt=0.1)

# ---- simulation ------------------------------------------------------------------------------
SIMULATION_FREQ_HZ = 240   # physics and control
END_MARGIN_SEC = 5.0       # [s] keep flying after the end of the reference
