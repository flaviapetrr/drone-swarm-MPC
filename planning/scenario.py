"""Scenario: a known world, the reference trajectory planned on it, and the hidden obstacles.

    world  = generate_corridor_world(seed)          known map (what the global planner sees)
    route  = plan_route(world)                      RRT* on the known map
    traj   = fit_trajectory(world, route)           reference
    hidden = place_hidden_obstacles(world, traj)    obstacles on the reference, unknown to the planner

The hidden obstacles are NOT added to the World: world.obstacle_set() keeps containing only the
known obstacles, so the planner (and anything else that only receives the world) cannot see them.
They live next to it in the Scenario, which also gives their geometry for the MPC and the
simulator (hidden_obstacle_set(), full_obstacle_set(), each obstacle's convex_parts()).

Reproducible: the same (seed, planner_seed, informed, overrides) gives the same scenario.
plan_route uses Python's global `random`, which build_scenario seeds with planner_seed; the
placement uses its own stream default_rng([seed, 1]). A scenario is saved as ONE JSON file with
the world, the trajectory knots (times, points: enough to rebuild the spline exactly), the
hidden obstacles and the build info.

Run from the repo root:
    python -m planning.scenario --seed 0 --save planning/scenarios/seed_0.json
    python -m planning.scenario --load planning/scenarios/seed_0.json --plot [--out file.png]
    python -m planning.scenario --seed 0 --plot
"""

import argparse
import json
import random
from dataclasses import dataclass, field

import numpy as np

from planning.rrt_star import plan_route
from planning.trajectory import Trajectory, fit_trajectory
from world_generation.generators import generate_corridor_world
from world_generation.geometry import ObstacleSet
from world_generation.hidden_obstacles import HiddenObstacle, place_hidden_obstacles
from world_generation.world import World, to_plain

SCENARIO_VERSION = 1


@dataclass
class Scenario:
    """world (known map), traj (reference Trajectory), hidden (list of HiddenObstacle), info."""

    world: World
    traj: Trajectory
    hidden: list
    info: dict = field(default_factory=dict)

    def hidden_obstacle_set(self):
        """ObstacleSet of the hidden obstacles only (distance_lb available)."""
        return ObstacleSet([part for h in self.hidden for part in h.obstacle.convex_parts()])

    def full_obstacle_set(self):
        """ObstacleSet of the known AND hidden obstacles: what is physically there."""
        return ObstacleSet(self.world.all_convex_parts()
                           + [part for h in self.hidden for part in h.obstacle.convex_parts()])

    def to_dict(self):
        return {"version": SCENARIO_VERSION,
                "info": to_plain(self.info),
                "world": self.world.to_dict(),
                "trajectory": {"times": self.traj.times.tolist(),
                               "points": self.traj.points.tolist()},
                "hidden": [h.to_dict() for h in self.hidden]}

    @classmethod
    def from_dict(cls, data):
        if data.get("version") != SCENARIO_VERSION:
            raise ValueError(f"Unsupported scenario version {data.get('version')}.")
        traj = Trajectory(data["trajectory"]["times"], data["trajectory"]["points"])
        return cls(world=World.from_dict(data["world"]), traj=traj,
                   hidden=[HiddenObstacle.from_dict(h) for h in data["hidden"]],
                   info=dict(data.get("info", {})))

    def save(self, path):
        """Write the scenario to one JSON file. Returns path."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)
        return path

    @classmethod
    def load(cls, path):
        """Read a scenario written by save()."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def build_scenario(seed, planner_seed=0, informed=False, verbose=False, **overrides):
    """Generate the world of `seed`, plan the reference, place the hidden obstacles.

    planner_seed seeds Python's global `random` before plan_route (default 0, the value used for
    the saved trajectories in planning/trajectories/). overrides are world_config parameters
    (e.g. PASS_RADIUS=0.5), passed to the generator; the placement reads them from world.params.
    """
    world = generate_corridor_world(seed, **overrides)
    random.seed(planner_seed)
    route, _ = plan_route(world, informed=informed, verbose=verbose)
    traj, fit_info = fit_trajectory(world, route, verbose=verbose)
    t, points, _, _ = traj.sample()
    hidden, place_info = place_hidden_obstacles(world, t, points)
    info = {"seed": seed, "planner_seed": planner_seed, "informed": informed,
            "overrides": overrides, "trajectory": fit_info, "placement": place_info}
    return Scenario(world, traj, hidden, info)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from world_generation.hidden_obstacles import describe_hidden, plot_hidden
    from world_generation.plot_world import plot_topdown

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=0, help="build the scenario of this world seed")
    source.add_argument("--load", help="load a scenario JSON instead of building one")
    parser.add_argument("--planner-seed", type=int, default=0, help="seed of plan_route's RNG")
    parser.add_argument("--informed", action="store_true", help="informed RRT* sampling")
    parser.add_argument("--save", help="write the scenario to this JSON file")
    parser.add_argument("--plot", action="store_true", help="top view with the hidden obstacles")
    parser.add_argument("--out", help="with --plot: save the figure here instead of showing it")
    args = parser.parse_args()

    if args.load:
        scenario = Scenario.load(args.load)
    else:
        scenario = build_scenario(args.seed, planner_seed=args.planner_seed,
                                  informed=args.informed, verbose=True)
    info = scenario.info
    print(f"world seed {info.get('seed')}, planner seed {info.get('planner_seed')}: "
          f"reference T = {scenario.traj.T:.1f} s, "
          f"{len(scenario.hidden)}/{len(scenario.world.legs())} legs with a hidden obstacle")
    print("\n".join(describe_hidden(scenario.hidden)))
    if args.save:
        scenario.save(args.save)
        print("saved", args.save)
    if args.plot:
        ax = plot_topdown(scenario.world)
        _, ref, _, _ = scenario.traj.sample()
        plot_hidden(ax, scenario.hidden, reference=ref)
        ax.set_title(f"scenario: world seed {info.get('seed')}, planner seed "
                     f"{info.get('planner_seed')}, {len(scenario.hidden)} hidden obstacles",
                     fontsize=9)
        if args.out:
            ax.figure.savefig(args.out, dpi=150, bbox_inches="tight")
            print("saved", args.out)
        else:
            plt.show()
