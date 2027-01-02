"""2D RRT* (Leonardo's planner) running on a generated World.

The corridor worlds are 2.5D (every wall is full height), so planning in the xy plane at a
fixed altitude z is enough. Collision checks use the World geometry: a point is free if a
sphere of radius world.inflation around it touches no obstacle and stays inside the arena.

Run: python -m planning.rrt_star --seed 0 --leg 2 (--informed)
"""

import argparse
import math
import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

from world_generation.geometry import is_point_free, is_segment_free

# Node class representing a state in the space
class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0

# RRT* algorithm
class RRTStar:
    def __init__(self, start, goal, world, z, step_size=0.6, max_iter=6000, informed=False):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])
        self.world = world
        self.obstacles = world.obstacle_set()
        # sample only where the inflated sphere fits inside the arena
        lo, hi = world.bounds[0] + world.inflation, world.bounds[1] - world.inflation
        self.x_range = (lo[0], hi[0])
        self.y_range = (lo[1], hi[1])
        self.step_size = step_size
        self.max_iter = max_iter
        self.goal_region_radius = 0.3
        self.search_radius = 1.0
        self.z = z
        self.node_list = [self.start]
        # node coordinates kept in a preallocated array (row i = node_list[i]) so that
        # nearest/neighbor queries are one vectorized numpy call instead of a Python loop
        self.coords = np.empty((max_iter + 1, 2))
        self.coords[0] = (self.start.x, self.start.y)
        self.path = None

        ##RRT* informed sampling parameters
        self.informed = informed #switch informed on/off
        self.solutions = []
        self.c_min = self.dist(self.start, self.goal)
        self.centre = ((self.start.x + self.goal.x) / 2, (self.start.y + self.goal.y) / 2)
        theta = math.atan2(self.goal.y - self.start.y, self.goal.x - self.start.x)
        self.cos_t, self.sin_t = math.cos(theta), math.sin(theta)

    def plan(self):
        for _ in range(self.max_iter):
            rand_node = self.get_random_node()
            nearest_node = self.get_nearest_node(self.node_list, rand_node)
            # a sample on an existing node (the goal, once reached) would only add a
            # zero-length duplicate: ~40% of the tree, in chains deep enough to overflow
            # the recursion in propagate_cost
            if self.dist(nearest_node, rand_node) < 1e-9:
                continue
            new_node = self.steer(nearest_node, rand_node)

            if not self.edge_free(nearest_node, new_node):
                continue

            neighbors = self.find_neighbors(new_node)
            new_node = self.choose_parent(neighbors, nearest_node, new_node)
            self.coords[len(self.node_list)] = (new_node.x, new_node.y)
            self.node_list.append(new_node)
            self.rewire(new_node, neighbors)

            if self.reached_goal(new_node) and self.edge_free(new_node, self.goal):
                self.solutions.append(new_node)

        candidates = [n for n in self.node_list
                    if self.reached_goal(n) and self.edge_free(n, self.goal)]
        if not candidates:
            return None
        best = min(candidates, key=lambda n: n.cost + self.dist(n, self.goal))
        self.path = self.generate_final_path(best) + [[self.goal.x, self.goal.y]]
        return self.path

    def propagate_cost(self, parent):
        # iterative (explicit stack): with informed sampling the tree can get deeper than
        # Python's recursion limit (seed 2, leg 4: straight leg, ellipse collapses to a
        # segment, branch 1044 nodes deep)
        stack = [parent]
        while stack:
            p = stack.pop()
            for node in self.node_list:
                if node.parent is p:
                    node.cost = p.cost + self.dist(p, node)
                    stack.append(node)

    def get_random_node(self):
        """Generate a random node in the map (in the informed ellipse once a path exists)."""
        if random.random() <= 0.2:
            return Node(self.goal.x, self.goal.y)
        c_best = self.best_cost()
        if self.informed and c_best < math.inf: #sample with informed RRT*
            return self.sample_informed(c_best)
        return Node(random.uniform(*self.x_range), random.uniform(*self.y_range))

    def dist(self, a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    def steer(self, from_node, to_node):
        d = self.dist(from_node, to_node)
        step = min(self.step_size, d)
        theta = math.atan2(to_node.y - from_node.y, to_node.x - from_node.x)
        new_node = Node(from_node.x + step * math.cos(theta),
                        from_node.y + step * math.sin(theta))
        new_node.cost = from_node.cost + step
        new_node.parent = from_node
        return new_node

    def point_free(self, x, y):
        return is_point_free(self.obstacles, self.world.bounds, self.world.inflation,
                             [x, y, self.z])

    def edge_free(self, a, b): #is straight line between two points free
        return is_segment_free(self.obstacles, self.world.bounds, self.world.inflation,
                               [a.x, a.y, self.z], [b.x, b.y, self.z])

    def find_neighbors(self, new_node):
        """Find nearby nodes within the search radius."""
        d2 = self.sq_dists_to(new_node)
        return [self.node_list[i] for i in np.flatnonzero(d2 < self.search_radius ** 2)]

    def sq_dists_to(self, node):
        """Squared distances from every tree node to node (array aligned with node_list)."""
        diff = self.coords[:len(self.node_list)] - (node.x, node.y)
        return np.einsum("ij,ij->i", diff, diff)

    def choose_parent(self, neighbors, nearest_node, new_node):
        """Choose the best parent for the new node based on cost."""
        min_cost = nearest_node.cost + self.dist(nearest_node, new_node)
        best_node = nearest_node

        for neighbor in neighbors:
            cost = neighbor.cost + self.dist(neighbor, new_node)
            if cost < min_cost and self.edge_free(neighbor, new_node):
                best_node = neighbor
                min_cost = cost

        new_node.cost = min_cost
        new_node.parent = best_node
        return new_node

    def rewire(self, new_node, neighbors):
        """Rewire the tree by checking if any neighbor should adopt the new node as a parent."""
        for neighbor in neighbors:
            cost = new_node.cost + self.dist(new_node, neighbor)
            if cost < neighbor.cost and self.edge_free(new_node, neighbor):
                neighbor.parent = new_node
                neighbor.cost = cost
                self.propagate_cost(neighbor)

    def reached_goal(self, node):
        """Check if the goal has been reached."""
        return self.dist(node, self.goal) < self.goal_region_radius

    def generate_final_path(self, goal_node):
        """Generate the final path from the start to the goal."""
        path = []
        node = goal_node
        while node is not None:
            path.append([node.x, node.y])
            node = node.parent
        return path[::-1]  # Reverse the path

    def get_nearest_node(self, node_list, rand_node):
        """Find the nearest node in the tree to the random node."""
        return node_list[np.argmin(self.sq_dists_to(rand_node))]

    def best_cost(self):
        if not self.solutions: #if no path reached the goal
            return math.inf #cost is infinite
        return min(n.cost + self.dist(n, self.goal) for n in self.solutions) #same quantity as in plan (length of full path for one solution node)

    def sample_informed(self, c_best):
        a = c_best / 2.0 #half the long axis of the ellipse of informed RRT*
        b = math.sqrt(max(c_best ** 2 - self.c_min ** 2, 0.0)) / 2.0 #half the short axis of the ellipse of informed RRT*
        while True:
            r = math.sqrt(random.random())
            phi = random.uniform(0.0, 2.0 * math.pi)
            ex = a * r * math.cos(phi)
            ey = b * r * math.sin(phi)
            x = self.centre[0] + self.cos_t * ex - self.sin_t * ey
            y = self.centre[1] + self.sin_t * ex + self.cos_t * ey
            if (self.x_range[0] <= x <= self.x_range[1]
                    and self.y_range[0] <= y <= self.y_range[1]):
                return Node(x, y)

    def plot(self, ax=None):
        from world_generation.plot_world import plot_topdown
        ax = plot_topdown(self.world, ax=ax)
        for n in self.node_list:
            if n.parent:
                ax.plot([n.x, n.parent.x], [n.y, n.parent.y], '-b', linewidth=0.3)
        if self.path:
            ax.plot([p[0] for p in self.path], [p[1] for p in self.path], '-g', linewidth=2)
        c_best = self.best_cost()
        if c_best < math.inf:
            b = math.sqrt(max(c_best ** 2 - self.c_min ** 2, 0.0))
            angle = math.degrees(math.atan2(self.goal.y - self.start.y,
                                            self.goal.x - self.start.x))
            ax.add_patch(Ellipse(self.centre, width=c_best, height=b, angle=angle,
                                 fill=False, linestyle='--', color='gray', linewidth=1.5))
        ax.plot(self.start.x, self.start.y, 'bo')
        ax.plot(self.goal.x, self.goal.y, 'ro')
        return ax

def shortcut_path(world, xy, z, margin=0.0):
    """Greedy line-of-sight shortcut of a 2D path (k, 2) flown at altitude z.

    From the current point, jump to the farthest later point that is reachable with a
    straight segment, then repeat from there. Segments are checked with the inflation
    increased by `margin`. A positive margin leaves clearance for later smoothing, but
    the raw RRT* path often runs closer than that to the obstacles, and then few
    shortcuts pass (seed 0, leg 3: 10 points left with margin 0, 21 with margin 0.15),
    hence the default 0. If no shortcut is free with the margin, the original next point
    is kept (that segment is already free with the plain inflation), so the result is
    always a valid path. The first and last points are kept.
    """
    obstacles = world.obstacle_set()
    inflation = world.inflation + margin

    def free(p, q):
        return is_segment_free(obstacles, world.bounds, inflation, [p[0], p[1], z], [q[0], q[1], z])

    out = [xy[0]]
    i, n = 0, len(xy)
    while i < n - 1:
        j = n - 1
        while j > i + 1 and not free(xy[i], xy[j]):
            j -= 1
        out.append(xy[j])
        i = j
    return np.array(out)


def plan_leg(world, a, b, step_size=0.6, max_iter=6000, retries=2, shortcut_margin=0.0,
             informed=False):
    """RRT* from via point a to via point b, both (3,) arrays.

    Plans in the xy plane at z = a[2] (walls are full height, so the altitude does not
    change what is free), shortens the path with shortcut_path (skipped if
    shortcut_margin is None), then gives each path point an altitude interpolated linearly
    in arc length from a[2] to b[2]. If no path is found, max_iter is doubled and the leg
    is planned again, up to `retries` times.

    Returns (path, planner): path is a (k, 3) array from a to b, planner the successful
    RRTStar (for plotting its tree). Raises RuntimeError if every attempt fails.
    """
    iters = max_iter
    for _ in range(retries + 1):
        planner = RRTStar(start=a[:2], goal=b[:2], world=world, z=a[2],
                          step_size=step_size, max_iter=iters, informed=informed)
        xy = planner.plan()
        if xy is not None:
            break
        iters *= 2
    else:
        raise RuntimeError(f"RRT* found no path from {a} to {b} "
                           f"(last attempt with {iters // 2} iterations)")

    xy = np.asarray(xy)
    if shortcut_margin is not None:
        xy = shortcut_path(world, xy, a[2], shortcut_margin)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    z = a[2] + (b[2] - a[2]) * s / s[-1]
    return np.column_stack([xy, z]), planner


def plan_route(world, step_size=0.6, max_iter=6000, retries=2, shortcut_margin=0.0,
               informed=False, verbose=False):
    """Full route start -> w1 -> ... -> goal, one RRT* per leg (see plan_leg).

    Returns (route, legs): route is the (N, 3) concatenation of the legs with the shared
    via points not repeated, legs the list of (path, planner) of each leg.
    """
    import time

    legs = []
    for i, (a, b) in enumerate(world.legs()):
        t0 = time.perf_counter()
        path, planner = plan_leg(world, a, b, step_size, max_iter, retries, shortcut_margin,
                                 informed)
        legs.append((path, planner))
        if verbose:
            print(f"leg {i}: {len(planner.node_list)} nodes, {len(path)} points, "
                  f"{time.perf_counter() - t0:.1f} s")
    route = np.vstack([legs[0][0]] + [path[1:] for path, _ in legs[1:]])
    return route, legs


def plot_route(world, route, legs=None, show_trees=False):
    """Top view of the route (optionally with each leg's RRT* tree) and its z profile."""
    from world_generation.plot_world import plot_topdown

    fig, (ax_top, ax_z) = plt.subplots(2, 1, figsize=(12, 10),
                                       gridspec_kw={"height_ratios": [3, 1]})
    plot_topdown(world, ax=ax_top)
    if show_trees and legs:
        for _, planner in legs:
            for n in planner.node_list:
                if n.parent:
                    ax_top.plot([n.x, n.parent.x], [n.y, n.parent.y], '-b', linewidth=0.2)
    if legs:
        for k, (_, planner) in enumerate(legs):
            raw = np.asarray(planner.path)
            ax_top.plot(raw[:, 0], raw[:, 1], '--', color="tab:purple", linewidth=1,
                        label="raw RRT*" if k == 0 else None)
    ax_top.plot(route[:, 0], route[:, 1], '-g', linewidth=2, label="route")
    ax_top.legend(loc="upper right")

    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))])
    ax_z.plot(s, route[:, 2], '-g')
    via = world.via_points()
    s_via = [s[np.argmin(np.linalg.norm(route - p, axis=1))] for p in via]
    ax_z.plot(s_via, via[:, 2], 'ko')
    ax_z.set_xlabel("arc length [m]")
    ax_z.set_ylabel("z [m]")
    ax_z.grid(True)
    return fig


# Main execution
if __name__ == "__main__":
    import time

    from world_generation.generators import generate_corridor_world

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="world seed")
    parser.add_argument("--leg", type=int, default=None,
                        help="plan only this leg (0 = start -> w1); default: full route")
    parser.add_argument("--iters", type=int, default=6000)
    parser.add_argument("--trees", action="store_true", help="draw the RRT* trees")
    parser.add_argument("--informed", action="store_true", help="use informed RRT* sampling")
    parser.add_argument("--out", default=None, help="save the plot here instead of showing it")
    args = parser.parse_args()

    random.seed(0)
    world = generate_corridor_world(args.seed)
    if args.leg is None:
        t0 = time.perf_counter()
        route, legs = plan_route(world, max_iter=args.iters, informed=args.informed,
                                 verbose=True)
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        print(f"route: {len(route)} points, {length:.1f} m, {time.perf_counter() - t0:.1f} s")
        plot_route(world, route, legs, show_trees=args.trees)
    else:
        a, b = world.legs()[args.leg]
        planner = RRTStar(start=a[:2], goal=b[:2], world=world, z=a[2], max_iter=args.iters,
                          informed=args.informed)
        t0 = time.perf_counter()
        path = planner.plan()
        print(f"leg {args.leg}: {len(planner.node_list)} nodes, "
              f"{'path found' if path else 'NO path'}, {time.perf_counter() - t0:.1f} s")
        planner.plot()
    if args.out:
        plt.savefig(args.out, dpi=150, bbox_inches="tight")
    else:
        plt.show()
