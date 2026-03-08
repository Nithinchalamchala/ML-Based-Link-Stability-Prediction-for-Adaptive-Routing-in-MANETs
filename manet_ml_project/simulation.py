"""
simulation.py - MANET Network Simulation with Random Waypoint Mobility

Simulates a Mobile Ad Hoc Network (MANET) with 30 nodes in a 500x500m area.
Nodes move using the Random Waypoint mobility model. At each timestep, the
connectivity graph is rebuilt based on a 100m communication range, and link
formation/breakage events are tracked for dataset generation.
"""

import numpy as np
import networkx as nx
from collections import defaultdict


class Node:
    """
    Represents a mobile node in the MANET using Random Waypoint mobility.

    The node picks a random destination, moves toward it at a random speed,
    optionally pauses, then picks a new destination.
    """

    def __init__(self, node_id, area_size=500.0, speed_range=(1.0, 10.0), pause_range=(0, 5)):
        self.node_id = node_id
        self.area_size = area_size
        self.speed_range = speed_range
        self.pause_range = pause_range

        # Initial random position
        self.x = np.random.uniform(0, area_size)
        self.y = np.random.uniform(0, area_size)

        # Velocity components
        self.vx = 0.0
        self.vy = 0.0
        self.speed = 0.0

        # Movement state
        self.destination = None
        self.pause_timer = 0
        self._pick_new_destination()

    def _pick_new_destination(self):
        """Pick a new random destination and compute velocity vector."""
        dest_x = np.random.uniform(0, self.area_size)
        dest_y = np.random.uniform(0, self.area_size)
        self.destination = (dest_x, dest_y)
        self.speed = np.random.uniform(*self.speed_range)

        dx = dest_x - self.x
        dy = dest_y - self.y
        dist = np.sqrt(dx**2 + dy**2)

        if dist > 0:
            self.vx = self.speed * dx / dist
            self.vy = self.speed * dy / dist
        else:
            self.vx = 0.0
            self.vy = 0.0

    def update(self, dt=1.0):
        """Update node position for one timestep."""
        if self.pause_timer > 0:
            self.pause_timer -= 1
            return

        # Check if we've reached the destination
        dx = self.destination[0] - self.x
        dy = self.destination[1] - self.y
        dist_to_dest = np.sqrt(dx**2 + dy**2)

        if dist_to_dest <= self.speed * dt:
            # Arrived at destination
            self.x = self.destination[0]
            self.y = self.destination[1]
            self.pause_timer = np.random.randint(*self.pause_range)
            self._pick_new_destination()
        else:
            # Move toward destination
            self.x += self.vx * dt
            self.y += self.vy * dt

            # Boundary enforcement
            self.x = np.clip(self.x, 0, self.area_size)
            self.y = np.clip(self.y, 0, self.area_size)

    def get_position(self):
        """Return current (x, y) position."""
        return (self.x, self.y)

    def get_velocity(self):
        """Return current (vx, vy) velocity."""
        return (self.vx, self.vy)


class MANETSimulation:
    """
    Complete MANET simulation engine.

    Manages node creation, mobility, connectivity graph updates, and
    link history tracking over the full simulation duration.
    """

    def __init__(self, num_nodes=30, area_size=500.0, comm_range=100.0,
                 num_timesteps=200, speed_range=(1.0, 10.0), seed=42):
        self.num_nodes = num_nodes
        self.area_size = area_size
        self.comm_range = comm_range
        self.num_timesteps = num_timesteps
        self.seed = seed

        np.random.seed(seed)

        # Create nodes
        self.nodes = [
            Node(i, area_size=area_size, speed_range=speed_range)
            for i in range(num_nodes)
        ]

        # Current connectivity graph
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(num_nodes))

        # ---- Link history tracking ----
        # link_start_time[(i,j)] = timestep when the current link was formed
        self.link_start_time = {}

        # link_history: list of (i, j, start_t, end_t) for ALL links ever
        self.link_history = []

        # Active links at each timestep: {t: set of (i,j) tuples}
        self.active_links_per_step = {}

        # Node positions at each timestep: {t: {node_id: (x,y)}}
        self.positions_per_step = {}

        # Node velocities at each timestep: {t: {node_id: (vx,vy)}}
        self.velocities_per_step = {}

        # Graphs at each timestep
        self.graphs_per_step = {}

    def _compute_distance(self, node_a, node_b):
        """Compute Euclidean distance between two nodes."""
        ax, ay = node_a.get_position()
        bx, by = node_b.get_position()
        return np.sqrt((ax - bx)**2 + (ay - by)**2)

    def _update_connectivity(self, timestep):
        """Rebuild the connectivity graph and track link changes."""
        new_links = set()

        # Determine active links based on communication range
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                dist = self._compute_distance(self.nodes[i], self.nodes[j])
                if dist <= self.comm_range:
                    link = (i, j)
                    new_links.add(link)

        old_links = set(self.link_start_time.keys())

        # Detect newly formed links
        for link in new_links - old_links:
            self.link_start_time[link] = timestep

        # Detect broken links
        for link in old_links - new_links:
            start_t = self.link_start_time.pop(link)
            self.link_history.append((link[0], link[1], start_t, timestep))

        # Store active links for this timestep
        self.active_links_per_step[timestep] = new_links.copy()

        # Rebuild networkx graph
        self.graph.clear_edges()
        for (i, j) in new_links:
            dist = self._compute_distance(self.nodes[i], self.nodes[j])
            self.graph.add_edge(i, j, distance=dist)

        # Store copy of graph
        self.graphs_per_step[timestep] = self.graph.copy()

    def run(self, verbose=True):
        """
        Run the full simulation for all timesteps.

        Returns:
            self (for chaining)
        """
        if verbose:
            print(f"[Simulation] Starting MANET simulation: {self.num_nodes} nodes, "
                  f"{self.area_size}x{self.area_size}m, range={self.comm_range}m, "
                  f"{self.num_timesteps} timesteps")

        for t in range(self.num_timesteps):
            # Store positions and velocities BEFORE updating
            self.positions_per_step[t] = {
                n.node_id: n.get_position() for n in self.nodes
            }
            self.velocities_per_step[t] = {
                n.node_id: n.get_velocity() for n in self.nodes
            }

            # Update connectivity
            self._update_connectivity(t)

            # Move nodes
            for node in self.nodes:
                node.update()

            if verbose and (t + 1) % 50 == 0:
                num_edges = len(self.active_links_per_step[t])
                print(f"  Timestep {t+1}/{self.num_timesteps}: {num_edges} active links")

        # Finalize any still-active links
        for link, start_t in self.link_start_time.items():
            self.link_history.append((link[0], link[1], start_t, self.num_timesteps))

        if verbose:
            print(f"[Simulation] Complete. Total link events recorded: {len(self.link_history)}")

        return self

    def get_node_positions_at(self, timestep):
        """Return dict of {node_id: (x, y)} at the given timestep."""
        return self.positions_per_step.get(timestep, {})

    def get_graph_at(self, timestep):
        """Return the networkx graph at the given timestep."""
        return self.graphs_per_step.get(timestep, nx.Graph())

    def get_active_links_at(self, timestep):
        """Return set of active links at the given timestep."""
        return self.active_links_per_step.get(timestep, set())
