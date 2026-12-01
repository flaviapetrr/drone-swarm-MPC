import numpy as np
import matplotlib.pyplot as plt
import math
import random

from world import OBSTACLES

# Node class representing a state in the space
class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0

# RRT* algorithm
class RRTStar:
    def __init__(self, start, goal, x_range, y_range, step_size=0.3, max_iter=6000):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])
        self.x_range = x_range
        self.y_range = y_range
        self.step_size = step_size
        self.max_iter = max_iter
        self.goal_region_radius = 0.3
        self.search_radius = 1.0
        self.z = 1.0
        self.margin = 0.2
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
        return not any(o.contains([x, y, self.z], self.margin) for o in OBSTACLES)

    def edge_free(self, a, b): #is straight line between two points free
        dist = math.hypot(b.x - a.x, b.y - a.y) #length of line
        n = max(2, int(dist / 0.05) + 1) #how many points to test
        for t in np.linspace(0.0, 1.0, n):
            if not self.point_free(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)):
                return False
        return True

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
    
    def plot(self):
        fig, ax = plt.subplots()
        for o in OBSTACLES:
            ax.add_patch(plt.Polygon(o.vertices()[:4, :2], color='r'))
        for n in self.node_list:
            if n.parent:
                ax.plot([n.x, n.parent.x], [n.y, n.parent.y], '-b', linewidth=0.3)
        if self.path:
            ax.plot([p[0] for p in self.path], [p[1] for p in self.path], '-g', linewidth=2)
        ax.plot(self.start.x, self.start.y, 'bo')
        ax.plot(self.goal.x, self.goal.y, 'ro')
        ax.set_xlim(*self.x_range)
        ax.set_ylim(*self.y_range)
        ax.set_aspect('equal')
        plt.show()

# Main execution
if __name__ == "__main__":
    random.seed(0)
    planner = RRTStar(start=[0, 0], goal=[5, 0],
                      x_range=(-6, 12), y_range=(-4, 8))
    planner.plan()
    planner.plot()