"""2D RRT* (Leonardo's planner) running on a generated World.

The corridor worlds are 2.5D (every wall is full height), so planning in the xy plane at a
fixed altitude z is enough. Collision checks use the World geometry: a point is free if a
sphere of radius world.inflation around it touches no obstacle and stays inside the arena.

Run: python -m planning.rrt_star --seed 0 --leg 0
"""

import argparse
import math
import random

import matplotlib.pyplot as plt
import numpy as np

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
    def __init__(self, start, goal, world, z, step_size=0.6, max_iter=6000):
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
        self.path = None

    def plan(self):
        for _ in range(self.max_iter):
            rand_node = self.get_random_node()
            nearest_node = self.get_nearest_node(self.node_list, rand_node)
            new_node = self.steer(nearest_node, rand_node)

            if not self.edge_free(nearest_node, new_node):
                continue

            neighbors = self.find_neighbors(new_node)
            new_node = self.choose_parent(neighbors, nearest_node, new_node)
            self.node_list.append(new_node)
            self.rewire(new_node, neighbors)

        candidates = [n for n in self.node_list
                    if self.reached_goal(n) and self.edge_free(n, self.goal)]
        if not candidates:
            return None
        best = min(candidates, key=lambda n: n.cost + self.dist(n, self.goal))
        self.path = self.generate_final_path(best) + [[self.goal.x, self.goal.y]]
        return self.path

    def propagate_cost(self, parent):
        for node in self.node_list:
            if node.parent is parent:
                node.cost = parent.cost + self.dist(parent, node)
                self.propagate_cost(node)

    def get_random_node(self):
        """Generate a random node in the map."""
        if random.random() > 0.2:
            rand_node = Node(random.uniform(*self.x_range), random.uniform(*self.y_range))
        else:
            rand_node = Node(self.goal.x, self.goal.y)
        return rand_node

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
        return [node for node in self.node_list
                if np.linalg.norm([node.x - new_node.x, node.y - new_node.y]) < self.search_radius]

    def choose_parent(self, neighbors, nearest_node, new_node):
        """Choose the best parent for the new node based on cost."""
        min_cost = nearest_node.cost + np.linalg.norm([new_node.x - nearest_node.x, new_node.y - nearest_node.y])
        best_node = nearest_node

        for neighbor in neighbors:
            cost = neighbor.cost + np.linalg.norm([new_node.x - neighbor.x, new_node.y - neighbor.y])
            if cost < min_cost and self.edge_free(neighbor, new_node):
                best_node = neighbor
                min_cost = cost

        new_node.cost = min_cost
        new_node.parent = best_node
        return new_node

    def rewire(self, new_node, neighbors):
        """Rewire the tree by checking if any neighbor should adopt the new node as a parent."""
        for neighbor in neighbors:
            cost = new_node.cost + np.linalg.norm([neighbor.x - new_node.x, neighbor.y - new_node.y])
            if cost < neighbor.cost and self.edge_free(new_node, neighbor):
                neighbor.parent = new_node
                neighbor.cost = cost
                self.propagate_cost(neighbor)

    def reached_goal(self, node):
        """Check if the goal has been reached."""
        return np.linalg.norm([node.x - self.goal.x, node.y - self.goal.y]) < self.goal_region_radius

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
        distances = [np.linalg.norm([node.x - rand_node.x, node.y - rand_node.y]) for node in node_list]
        nearest_node = node_list[np.argmin(distances)]
        return nearest_node

    def plot(self, ax=None):
        from world_generation.plot_world import plot_topdown
        ax = plot_topdown(self.world, ax=ax)
        for n in self.node_list:
            if n.parent:
                ax.plot([n.x, n.parent.x], [n.y, n.parent.y], '-b', linewidth=0.3)
        if self.path:
            ax.plot([p[0] for p in self.path], [p[1] for p in self.path], '-g', linewidth=2)
        ax.plot(self.start.x, self.start.y, 'bo')
        ax.plot(self.goal.x, self.goal.y, 'ro')
        return ax

# Main execution
if __name__ == "__main__":
    import time

    from world_generation.generators import generate_corridor_world

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="world seed")
    parser.add_argument("--leg", type=int, default=0, help="leg index (0 = start -> w1)")
    parser.add_argument("--iters", type=int, default=6000)
    parser.add_argument("--out", default=None, help="save the plot here instead of showing it")
    args = parser.parse_args()

    random.seed(0)
    world = generate_corridor_world(args.seed)
    a, b = world.legs()[args.leg]
    planner = RRTStar(start=a[:2], goal=b[:2], world=world, z=a[2], max_iter=args.iters)
    t0 = time.perf_counter()
    path = planner.plan()
    print(f"leg {args.leg}: {len(planner.node_list)} nodes, "
          f"{'path found' if path else 'NO path'}, {time.perf_counter() - t0:.1f} s")
    planner.plot()
    if args.out:
        plt.savefig(args.out, dpi=150, bbox_inches="tight")
    else:
        plt.show()
