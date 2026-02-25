import os
import sys
import time
import numpy as np
import scipy as sci
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.spatial.distance import pdist, squareform
import pandas as pd


# --- Physical Setup ---
k_B = 1.38e-23        # Joules/Kelvin
T_target = 300        # Kelvin (Room Temp)
mass_He = 6.64e-27    # kg (Helium)
box_size_m = 1e-6     # 1 micrometer

# Calculate required velocity scale (RMS velocity)
# v_rms = sqrt(2 * kB * T / m)
v_scale = np.sqrt(2 * k_B * T_target / mass_He) 

# Adjust t_step to resolve collisions at this speed
# (Particle should travel < 10% of its radius per step)
particle_rad = 2e-8   # 20 nanometers
t_step = (0.1 * particle_rad) / v_scale


class Molecule(object):
    def __init__(self, molecule, position, velocity, mass=1, radius=0.1, color="black"):
        self.molecule = molecule
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.mass = mass
        self.radius = radius
        self.color = color

    def set_position(self, position):
        self.position = np.array(position, dtype=float)
        
    def set_velocity(self, velocity):
        self.velocity = np.array(velocity, dtype=float)
        
    def set_color(self, color):
        self.color = color
    
    def set_mass(self, mass):
        self.mass = mass

    def get_position(self):
        return self.position
    
    def get_velocity(self):
        return self.velocity
        
    def get_color(self):
        return self.color
        
    def get_mass(self):
        return self.mass
    

class Box(object):
    def __init__(self, box_dim, shape='square', center=[0,0]):
        self.box_dim = np.array(box_dim) 
        self.shape = shape
        self.center = np.array(center)
        self.radius = self.box_dim[0] / 2 if shape == "circle" else None
        
        if self.shape == "square" or self.shape == "circle":
            self.spatial_dim = len(box_dim)
        else:
            raise ValueError("Unsupported shape: {}".format(shape))
            
    def get_dim(self):
        return 2 # Only 2D supported for now

    def get_volume(self):
        if self.shape == "square":
            return np.prod(self.box_dim)
        elif self.shape == "circle":
            return np.pi * self.box_dim[0] * self.box_dim[1]

    def get_perimeter(self):
        """Returns the length of the boundary for pressure calculations."""
        if self.shape == "square":
            return 2 * (self.box_dim[0] + self.box_dim[1])
        elif self.shape == "circle":
            a, b = self.box_dim[0], self.box_dim[1]
            if a == b:
                return 2 * np.pi * self.box_dim[0]
            else:
                # Ramanujan approximation for ellipse perimeter
                return np.pi * (3*(a+b) - np.sqrt((3*a + b)*(a + 3*b)))

    def is_outside(self, pos, radius=0):
        rel_pos = pos - self.center
        if self.shape == "square":
            return np.any(np.abs(rel_pos) > (self.box_dim / 2 - radius))
        elif self.shape == "circle":
            a, b = self.box_dim[0], self.box_dim[1]
            if a == b:
                return np.linalg.norm(rel_pos) > (self.box_dim[0] - radius)
            else:
                return np.sum((rel_pos / self.box_dim)**2) > 1
        return False # Why?

    def get_normal(self, pos):
        rel_pos = pos - self.center
        if self.shape == "square":
            n = np.zeros_like(rel_pos)
            idx = np.argmax(np.abs(rel_pos) / self.box_dim)
            n[idx] = -np.sign(rel_pos[idx])
            return n
        elif self.shape == "circle":
            a, b = self.box_dim[0], self.box_dim[1]
            if a == b:
                dist = np.linalg.norm(rel_pos)
                return -rel_pos / dist if dist > 0 else np.array([1, 0])
            else:
                grad = rel_pos / (self.box_dim**2)
                norm = np.linalg.norm(grad)
                return -grad / norm if norm > 0 else np.array([1, 0])

    def get_bounds(self):
        if self.shape == "square":
            low = self.center - self.box_dim / 2
            high = self.center + self.box_dim / 2
        elif self.shape == "circle":
            a, b = self.box_dim[0], self.box_dim[1]
            if a == b:
                r = self.box_dim[0]
                low = self.center - r
                high = self.center + r
            else:
                low = self.center - self.box_dim
                high = self.center + self.box_dim
        return low, high
            
    def create_figure(self, dpi=100):
        a, b = self.box_dim[0], self.box_dim[1]
        if a==b:
            aspect = 1.0
        else:
            aspect = b / a
        fig = plt.figure(figsize=(6, 6 * aspect), dpi=dpi)
        return fig

    def set_limits(self, ax):
        low, high = self.get_bounds()
        margin = (high - low) * 0.1
        ax.set_xlim([low[0] - margin[0], high[0] + margin[0]])
        ax.set_ylim([low[1] - margin[1], high[1] + margin[1]])
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])

    def draw(self, ax):
        a, b = self.box_dim[0], self.box_dim[1]
        if self.shape == "square":
            w, h = self.box_dim
            rect = plt.Rectangle(self.center - self.box_dim/2, w, h, fill=False, color='black', lw=2)
            ax.add_patch(rect)
        elif self.shape == "circle":
            if a==b:
                circ = plt.Circle(self.center, self.box_dim[0], fill=False, color='black', lw=2)
                ax.add_patch(circ)
            else:
                from matplotlib.patches import Ellipse
                ell = Ellipse(self.center, self.box_dim[0]*2, self.box_dim[1]*2, fill=False, color='black', lw=2)
                ax.add_patch(ell)


class Simulation(object):
    def __init__(self, name, t_step=0.01, collision=True, potential="hard_sphere", box=None, molecules=None, pos_dist="uniform", v_dist="normal"):
            self.name = name
            self.t_step = t_step
            self.particle_radius = molecules.radius 
            self.collision = collision
            self.potential = potential
            self.box = box
            self.molecules = []
            self.dim = 2

            # Physical tracking
            self.num_particles = 0
            self.wall_momentum = 0.0
            self.wall_collisions = 0
            self.L = box.get_perimeter() # Necessary for pressure calc
            self.pos_dist = pos_dist
            self.v_dist = v_dist
            self.specs = []
            
            # Matrices (initialized in make_matrix)
            self.positions = None
            self.velocities = None
            self.masses = None
            self.distances = None

    def generate_initial_position(self, n, center=None, dist="uniform"):
        if center is None: center = self.box.center
        low, high = self.box.get_bounds()
        margin = self.particle_radius
        points = []

        if self.box.shape == "square":
            return np.random.uniform(low + margin, high - margin, size=(n, 2))

        elif self.box.shape == "circle":
            a, b = self.box.box_dim
            while len(points) < n:
                batch_size = (n - len(points)) * 2 # Sample extra to account for misses
                xs = np.random.uniform(center[0] - a + margin, center[0] + a - margin, batch_size)
                ys = np.random.uniform(center[1] - b + margin, center[1] + b - margin, batch_size)
                
                # Ellipse / Circle equation: (x/a)^2 + (y/b)^2 <= 1
                mask = ((xs - center[0]) / (a - margin))**2 + ((ys - center[1]) / (b - margin))**2 <= 1
                valid = np.column_stack((xs[mask], ys[mask]))
                points.extend(valid)
            return np.array(points[:n])

    def generate_initial_velocity(self, n, sigma_square=1, dist='normal'):
            if dist == 'normal':
                scale = sigma_square
                return np.random.normal(0, scale, size=(n, 2))
            elif dist == 'uniform':
                limit = np.sqrt(3 * sigma_square) 
                return np.random.uniform(-limit, limit, size=(n, 2))
            elif dist == 'constant':
                # Every particle starts moving right at the same speed
                return np.tile(np.array([sigma_square, 0]), (n, 1))
            else:
                raise ValueError("Unsupported distribution: {}".format(dist))

    def _populate_from_spec(self, spec):
        positions = self.generate_initial_position(spec["n"], dist=self.pos_dist)
        n_count = len(positions)
        velocities = self.generate_initial_velocity(n_count, sigma_square=spec["v_std"], dist=self.v_dist)

        for i in range(n_count):
            m = Molecule(
                spec["molecule"],
                position=positions[i],
                velocity=velocities[i],
                color=spec["color"],
                mass=1.0,
                radius=self.particle_radius
            )
            self.molecules.append(m)

    def _reset_molecules_from_specs(self):
        self.molecules = []
        for spec in self.specs:
            self._populate_from_spec(spec)
        self.num_particles = len(self.molecules)

    def add_molecules(self, molecule, n, v_mean, v_std, color="black"):
        spec = {
            "molecule": molecule,
            "n": n,
            "v_mean": v_mean,
            "v_std": v_std,
            "color": color
        }
        self.specs.append(spec)
        self._populate_from_spec(spec)
        self.num_particles = len(self.molecules)

    def make_matrix(self):
        self.num_particles = len(self.molecules)
        if self.num_particles == 0: return

        self.positions = np.array([m.get_position() for m in self.molecules])
        self.velocities = np.array([m.get_velocity() for m in self.molecules])
        self.masses = np.array([m.get_mass() for m in self.molecules])
        
        if self.num_particles > 1:
            self.distances = squareform(pdist(self.positions))
            np.fill_diagonal(self.distances, 1e5)
        else:
            self.distances = np.array([[1e5]])

    def update_positions(self):
        # Resolve Collisions first (Impulse based)
        if self.collision and self.num_particles > 1:
            collision_pairs = np.argwhere(self.distances < 2 * self.particle_radius)
            processed = set()
            for idx1, idx2 in collision_pairs:
                if idx1 >= idx2 or (idx1, idx2) in processed: continue
                
                m1, m2 = self.molecules[idx1], self.molecules[idx2]
                x1, x2 = self.positions[idx1], self.positions[idx2]
                u1, u2 = self.velocities[idx1], self.velocities[idx2]
                
                # Check if they are actually moving toward each other
                rel_pos = x1 - x2
                rel_vel = u1 - u2
                if np.dot(rel_vel, rel_pos) < 0:
                    m1_m, m2_m = m1.get_mass(), m2.get_mass()
                    common = 2 / (m1_m + m2_m) * np.dot(rel_vel, rel_pos) / np.sum(rel_pos**2)
                    
                    m1.set_velocity(u1 - m2_m * common * rel_pos)
                    m2.set_velocity(u2 + m1_m * common * rel_pos)
                processed.add((idx1, idx2))

        # Integrate and Check Walls
        for m in self.molecules:
            x = m.get_position()
            v = m.get_velocity()
            x_next = x + v * self.t_step

            if self.box.is_outside(x_next, radius=self.particle_radius):
                n_hat = self.box.get_normal(x_next)
                if np.dot(v, n_hat) < 0:
                    v_perp = np.dot(v, n_hat)
                    v = v - 2 * v_perp * n_hat
                    self.wall_momentum += 2 * m.get_mass() * np.abs(v_perp)
                    x_next = x + v * self.t_step
                    self.wall_collisions += 1

            m.set_velocity(v)
            m.set_position(x_next)
        
        self.make_matrix() # Sync matrices with object states

    def get_temperature(self):
        if self.num_particles == 0: return 0
        # Average Kinetic Energy in 2D
        speeds_sq = np.sum(self.velocities**2, axis=1)
        ke_total = 0.5 * np.sum(self.masses * speeds_sq)
        return ke_total / self.num_particles

    def run_simulation(self, max_time, data_prefix="sim_results", runs=1):
            if runs < 1:
                raise ValueError("runs must be >= 1")
            print(f"Starting simulation: {self.name} | runs={runs}")
            self.n_iters = int(np.floor(max_time / self.t_step))

            avg_temp = np.zeros(self.n_iters, dtype=np.float64)
            avg_pressure = np.zeros(self.n_iters, dtype=np.float64)
            avg_final_speed = None
            avg_final_pos = None
            first_run_x_dynamics = None

            for run_idx in range(runs):
                self.wall_momentum = 0.0
                self.wall_collisions = 0
                self._reset_molecules_from_specs()
                self.make_matrix()

                run_x_dynamics = np.zeros((self.num_particles, self.dim, self.n_iters), dtype=np.float32)
                run_v_dynamics = np.zeros((self.num_particles, self.n_iters), dtype=np.float32)
                run_temp = np.zeros(self.n_iters, dtype=np.float64)
                run_pressure = np.zeros(self.n_iters, dtype=np.float64)

                for i in range(self.n_iters):
                    run_x_dynamics[:, :, i] = self.positions
                    run_v_dynamics[:, i] = np.linalg.norm(self.velocities, axis=1)
                    run_temp[i] = self.get_temperature()

                    total_time = (i + 1) * self.t_step
                    run_pressure[i] = self.wall_momentum / (total_time * self.L)

                    if i % 200 == 0:
                        print(
                            f"Run:{run_idx + 1:02d}/{runs:02d} | "
                            f"Step:{i:04d} | T:{run_temp[i]:.3e} | P:{run_pressure[i]:.3e}"
                        )

                    self.update_positions()

                avg_temp += run_temp
                avg_pressure += run_pressure

                run_final_speed = run_v_dynamics[:, -1]
                run_final_pos = run_x_dynamics[:, :, -1]

                if avg_final_speed is None:
                    avg_final_speed = run_final_speed.astype(np.float64)
                    avg_final_pos = run_final_pos.astype(np.float64)
                else:
                    avg_final_speed += run_final_speed
                    avg_final_pos += run_final_pos

                if run_idx == 0:
                    first_run_x_dynamics = run_x_dynamics

            self.temp_dynamics = avg_temp / runs
            self.pressure_dynamics = avg_pressure / runs
            avg_final_speed = avg_final_speed / runs
            avg_final_pos = avg_final_pos / runs
            self.x_dynamics = first_run_x_dynamics

            self.save_data(
                data_prefix,
                final_speed=avg_final_speed,
                final_pos=avg_final_pos,
                animation_coords=first_run_x_dynamics,
                runs=runs
            )
            return self.pressure_dynamics[-1]

    def save_data(self, prefix, final_speed=None, final_pos=None, animation_coords=None, runs=1):
        print(f"Saving data to {prefix}...")
        
        # 1. Save Thermodynamical Quantities (CSV)
        # We include Temp and Pressure. For Radial/Velocity distributions, 
        # we save the FINAL state of all particles so the plotter can re-bin them.
        thermo_data = pd.DataFrame({
            'time': np.arange(self.n_iters) * self.t_step,
            'temperature': self.temp_dynamics,
            'pressure': self.pressure_dynamics
        })
        thermo_data.to_csv(f"{prefix}_thermo.csv", index=False)

        # 2. Save Snapshot for Distributions (CSV)
        # This saves the final speeds and final positions for Radial/Histogram plots
        if final_speed is None:
            final_speed = self.v_dynamics[:, -1]
        if final_pos is None:
            final_pos = self.x_dynamics[:, :, -1]

        final_state = pd.DataFrame({
            'final_speed': final_speed,
            'final_pos_x': final_pos[:, 0],
            'final_pos_y': final_pos[:, 1]
        })
        final_state.to_csv(f"{prefix}_final_snapshot.csv", index=False)

        # 3. Save Animation Data (NumPy Binary)
        # Saving the full 3D array: (particles, xy, frames)
        # This is the "Second Output" you requested.
        if animation_coords is None:
            animation_coords = self.x_dynamics
        np.save(f"{prefix}_animation_coords.npy", animation_coords)
        
        # Metadata needed for plotting (Box size, radius)
        metadata = {
            'box_dim': self.box.box_dim,
            'shape': self.box.shape,
            'particle_radius': self.particle_radius,
            't_step': self.t_step,
            'runs': runs
        }
        np.save(f"{prefix}_metadata.npy", metadata)
        print("Data export complete.")


class SimulationVerlet(object):
    def __init__(
        self,
        name,
        t_step=0.01,
        collision=True,
        potential="LJ",
        box=None,
        molecules=None,
        pos_dist="uniform",
        v_dist="normal",
        lj_sigma=1.0,
        lj_epsilon=1.0,
        lj_cutoff=None
    ):
        # Similar to Simulation but with Verlet integration and support for potentials
        self.name = name
        self.t_step = t_step
        self.collision = collision
        self.potential = potential
        self.box = box
        self.molecules = []
        self.dim = 2

        self.num_particles = 0
        self.wall_momentum = 0.0
        self.wall_collisions = 0
        self.L = box.get_perimeter() if box else 1.0
        self.pos_dist = pos_dist
        self.v_dist = v_dist
        self.particle_radius = molecules.radius 
        self.lj_sigma = float(lj_sigma)
        self.lj_epsilon = float(lj_epsilon)
        self.lj_cutoff = 2.5 * self.lj_sigma if lj_cutoff is None else float(lj_cutoff)

        self.positions = None
        self.velocities = None
        self.masses = None
        self.forces = None
        self.distances = None

    def generate_initial_position(self, n, center=None, dist="uniform"):
        # Same as Simulation
        if center is None: center = self.box.center
        low, high = self.box.get_bounds()
        margin = self.particle_radius
        points = []

        if self.box.shape == "square":
            return np.random.uniform(low + margin, high - margin, size=(n, 2))

        elif self.box.shape == "circle":
            a, b = self.box.box_dim
            while len(points) < n:
                batch_size = (n - len(points)) * 2 # Sample extra to account for misses
                xs = np.random.uniform(center[0] - a + margin, center[0] + a - margin, batch_size)
                ys = np.random.uniform(center[1] - b + margin, center[1] + b - margin, batch_size)
                
                # Ellipse / Circle equation: (x/a)^2 + (y/b)^2 <= 1
                mask = ((xs - center[0]) / (a - margin))**2 + ((ys - center[1]) / (b - margin))**2 <= 1
                valid = np.column_stack((xs[mask], ys[mask]))
                points.extend(valid)
            return np.array(points[:n])

    def generate_initial_position_nonoverlap(self, n, min_distance, center=None, max_tries_per_particle=5000):
        if center is None:
            center = self.box.center
        low, high = self.box.get_bounds()
        margin = self.particle_radius
        positions = []

        for _ in range(n):
            placed = False
            for _ in range(max_tries_per_particle):
                if self.box.shape == "square":
                    candidate = np.random.uniform(low + margin, high - margin, size=2)
                elif self.box.shape == "circle":
                    a, b = self.box.box_dim
                    x = np.random.uniform(center[0] - a + margin, center[0] + a - margin)
                    y = np.random.uniform(center[1] - b + margin, center[1] + b - margin)
                    if ((x - center[0]) / (a - margin))**2 + ((y - center[1]) / (b - margin))**2 > 1:
                        continue
                    candidate = np.array([x, y], dtype=float)
                else:
                    raise ValueError(f"Unsupported box shape for non-overlap init: {self.box.shape}")

                if not positions:
                    positions.append(candidate)
                    placed = True
                    break

                d2 = np.sum((np.array(positions) - candidate)**2, axis=1)
                if np.all(d2 >= min_distance**2):
                    positions.append(candidate)
                    placed = True
                    break

            if not placed:
                raise RuntimeError(
                    "Could not place particles without overlap. "
                    "Reduce particle count, reduce min_distance, or increase box size."
                )

        return np.array(positions, dtype=float)
    
    def generate_initial_velocity(self, n, sigma_square=1, dist='normal'):
        # Same as Simulation
        if dist == 'normal':
            scale = sigma_square
            return np.random.normal(0, scale, size=(n, 2))
        elif dist == 'uniform':
            limit = np.sqrt(3 * sigma_square) 
            return np.random.uniform(-limit, limit, size=(n, 2))
        elif dist == 'constant':
            # Every particle starts moving right at the same speed
            return np.tile(np.array([sigma_square, 0]), (n, 1))
        else:
            raise ValueError("Unsupported distribution: {}".format(dist))
        
    def add_molecules(self, molecule, n, v_mean, v_std, color="black"):
        # Similar to Simulation but also initializes forces to zero
        v_dist = self.v_dist 
        pos_dist = self.pos_dist

        if self.potential == "LJ":
            # Avoid near-singular LJ forces at startup by enforcing finite spacing.
            # Use the LJ force minimum radius to avoid enormous initial repulsive impulses.
            r_eq = (2.0 ** (1.0 / 6.0)) * self.lj_sigma
            min_dist = max(r_eq, 2.0 * self.particle_radius)
            positions = self.generate_initial_position_nonoverlap(n, min_distance=min_dist)
        else:
            positions = self.generate_initial_position(n, dist=pos_dist)
        n_count = len(positions)
        velocities = self.generate_initial_velocity(n_count, sigma_square=v_std, dist=v_dist)
        
        for i in range(n_count):
            m = Molecule(molecule, position=positions[i], velocity=velocities[i], 
                         color=color, mass=1.0, radius=self.particle_radius)
            self.molecules.append(m)
        self.num_particles = len(self.molecules)
        self.forces = np.zeros((self.num_particles, self.dim), dtype=np.float64)

    def make_matrix(self):
        # Similar to Simulation but also initializes forces to zero
        self.num_particles = len(self.molecules)
        if self.num_particles == 0: return

        self.positions = np.array([m.get_position() for m in self.molecules])
        self.velocities = np.array([m.get_velocity() for m in self.molecules])
        self.masses = np.array([m.get_mass() for m in self.molecules])
        
        if self.num_particles > 1:
            self.distances = squareform(pdist(self.positions))
            np.fill_diagonal(self.distances, 1e5)
        else:
            self.distances = np.array([[1e5]])
        
        # Reset forces for Verlet
        self.forces = np.zeros((self.num_particles, self.dim), dtype=np.float64)

    def compute_forces(self):
            # Lennard-Jones pair force:
            # F_ij = 24*eps*(2*(sigma/r)^12 - (sigma/r)^6) * (r_vec / r^2)
            if self.num_particles < 2 or self.potential != "LJ":
                self.forces = np.zeros((self.num_particles, self.dim), dtype=np.float64)
                return

            diff = self.positions[:, np.newaxis, :] - self.positions[np.newaxis, :, :]
            r2 = np.sum(diff**2, axis=-1)

            np.fill_diagonal(r2, np.inf)
            cutoff2 = self.lj_cutoff ** 2
            valid = (r2 < cutoff2) & (r2 > 1e-12)

            inv_r2 = np.zeros_like(r2)
            inv_r2[valid] = 1.0 / r2[valid]
            sig2_over_r2 = (self.lj_sigma ** 2) * inv_r2
            sig6 = sig2_over_r2 ** 3
            sig12 = sig6 ** 2

            force_scalar = np.zeros_like(r2)
            force_scalar[valid] = 24.0 * self.lj_epsilon * (2.0 * sig12[valid] - sig6[valid]) * inv_r2[valid]
            self.forces = np.sum(diff * force_scalar[:, :, np.newaxis], axis=1)

    def update_positions(self):
        accel = self.forces / self.masses[:, np.newaxis]
        v_half = self.velocities + 0.5 * accel * self.t_step
        self.positions += v_half * self.t_step
        v_half = self.handle_wall_collisions(v_half)
        self.compute_forces()
        new_accel = self.forces / self.masses[:, np.newaxis]
        self.velocities = v_half + 0.5 * new_accel * self.t_step

    def handle_wall_collisions(self, v_half):
        low, high = self.box.get_bounds()
        margin = self.particle_radius
        # Right wall (outward normal +x)
        hit_right = self.positions[:, 0] > (high[0] - margin)
        bounce_right = hit_right & (v_half[:, 0] > 0)
        if np.any(bounce_right):
            self.wall_momentum += np.sum(2 * self.masses[bounce_right] * np.abs(v_half[bounce_right, 0]))
            self.wall_collisions += np.count_nonzero(bounce_right)
            v_half[bounce_right, 0] *= -1
        self.positions[hit_right, 0] = high[0] - margin

        # Left wall (outward normal -x)
        hit_left = self.positions[:, 0] < (low[0] + margin)
        bounce_left = hit_left & (v_half[:, 0] < 0)
        if np.any(bounce_left):
            self.wall_momentum += np.sum(2 * self.masses[bounce_left] * np.abs(v_half[bounce_left, 0]))
            self.wall_collisions += np.count_nonzero(bounce_left)
            v_half[bounce_left, 0] *= -1
        self.positions[hit_left, 0] = low[0] + margin

        # Top wall (outward normal +y)
        hit_top = self.positions[:, 1] > (high[1] - margin)
        bounce_top = hit_top & (v_half[:, 1] > 0)
        if np.any(bounce_top):
            self.wall_momentum += np.sum(2 * self.masses[bounce_top] * np.abs(v_half[bounce_top, 1]))
            self.wall_collisions += np.count_nonzero(bounce_top)
            v_half[bounce_top, 1] *= -1
        self.positions[hit_top, 1] = high[1] - margin

        # Bottom wall (outward normal -y)
        hit_bottom = self.positions[:, 1] < (low[1] + margin)
        bounce_bottom = hit_bottom & (v_half[:, 1] < 0)
        if np.any(bounce_bottom):
            self.wall_momentum += np.sum(2 * self.masses[bounce_bottom] * np.abs(v_half[bounce_bottom, 1]))
            self.wall_collisions += np.count_nonzero(bounce_bottom)
            v_half[bounce_bottom, 1] *= -1
        self.positions[hit_bottom, 1] = low[1] + margin

        return v_half

    def get_temperature(self):
        # Same as Simulation
        if self.num_particles == 0: return 0
        speeds_sq = np.sum(self.velocities**2, axis=1)
        ke_total = 0.5 * np.sum(self.masses * speeds_sq)
        return ke_total / self.num_particles
    
    def run_simulation(self, max_time, data_prefix="sim_results"):
        # Similar structure to Simulation but with Verlet-specific updates
        print(f"Starting simulation: {self.name}")
        self.make_matrix()
        self.compute_forces()
        self.n_iters = int(np.floor(max_time / self.t_step))
        
        # Pre-allocate memory (same as Simulation)
        self.x_dynamics = np.zeros((self.num_particles, self.dim, self.n_iters), dtype=np.float32)
        self.v_dynamics = np.zeros((self.num_particles, self.n_iters), dtype=np.float32)
        self.temp_dynamics = np.zeros(self.n_iters)
        self.pressure_dynamics = np.zeros(self.n_iters)
        
        for i in range(self.n_iters):
            # Store data (same as Simulation)
            self.x_dynamics[:,:,i] = self.positions
            self.v_dynamics[:,i] = np.linalg.norm(self.velocities, axis=1)
            self.temp_dynamics[i] = self.get_temperature()
            
            total_time = (i + 1) * self.t_step
            self.pressure_dynamics[i] = self.wall_momentum / (total_time * self.L)
            
            if i % 200 == 0:
                print(f"Step:{i:04d} | T:{self.temp_dynamics[i]:.3e} | P:{self.pressure_dynamics[i]:.3e}")
            
            self.update_positions()
        
        # After loop, trigger data saving (same as Simulation)
        self.save_data(data_prefix)
        return self.pressure_dynamics[-1]
    
    def save_data(self, prefix):
        # Same as Simulation
        print(f"Saving data to {prefix}...")
        
        thermo_data = pd.DataFrame({
            'time': np.arange(self.n_iters) * self.t_step,
            'temperature': self.temp_dynamics,
            'pressure': self.pressure_dynamics
        })
        thermo_data.to_csv(f"{prefix}_thermo.csv", index=False)

        final_state = pd.DataFrame({
            'final_speed': self.v_dynamics[:, -1],
            'final_pos_x': self.x_dynamics[:, 0, -1],
            'final_pos_y': self.x_dynamics[:, 1, -1]
        })
        final_state.to_csv(f"{prefix}_final_snapshot.csv", index=False)

        np.save(f"{prefix}_animation_coords.npy", self.x_dynamics)
        
        metadata = {
            'box_dim': self.box.box_dim,
            'shape': self.box.shape,
            'particle_radius': self.particle_radius,
            't_step': self.t_step,
            'potential': self.potential,
            'lj_sigma': self.lj_sigma,
            'lj_epsilon': self.lj_epsilon,
            'lj_cutoff': self.lj_cutoff
        }
        np.save(f"{prefix}_metadata.npy", metadata)
        print("Data export complete.")


# simulation parameters
time_step = 0.01
particle_radius = 0.001
particle_color = "black"
number_of_particles = 100 # so far it goes up to 12000 without crashing without LJ
total_time = 5.0
runs = 1
pos_dist = "uniform"
v_dist = "constant"
run_lj = True

output_dir = "/home/kaynan_pompeu/CAMB2/CAMB-HDS/projects/stat_mec_proj/c_plus_plus_projects"

the_box = Box(box_dim=[1, 1], shape="square")


# simulation hard-sphere without particle-particle collisions
"""sim_no_collision = Simulation(t_step=time_step, name="No-Collision", box=the_box, molecules=Molecule(molecule="P", position=[0,0], velocity=[0,0], radius=particle_radius), pos_dist=pos_dist, v_dist=v_dist, collision=False)
file_prefix_no_collision = f"v_{v_dist}-{sim_no_collision.name}_runs_{runs}_{number_of_particles}_particles"
full_path_no_collision = os.path.join(output_dir, file_prefix_no_collision)
sim_no_collision.add_molecules("Gas", n=number_of_particles, v_mean=1.0, v_std=0.5)
sim_no_collision.run_simulation(total_time, full_path_no_collision, runs=runs)

# simulation hard-sphere with impulse-based collisions
sim = Simulation(t_step=time_step, name="Hard-spheres", box=the_box, molecules=Molecule(molecule="P", position=[0,0], velocity=[0,0], radius=particle_radius), pos_dist=pos_dist, v_dist=v_dist, collision=True)
file_prefix = f"v_{v_dist}-{sim.name}_runs_{runs}_{number_of_particles}_particles"
full_path = os.path.join(output_dir, file_prefix)
sim.add_molecules("Gas", n=number_of_particles, v_mean=1.0, v_std=0.5)
sim.run_simulation(total_time, full_path, runs=runs)"""

# simulation verlet with Lennard-Jones potential (reduced units for testing)
if run_lj:
    lj_sigma = 2.0 * particle_radius
    lj_epsilon = 1.0
    sim_lj = SimulationVerlet(
        t_step=1e-4,
        name="LJ-Sim",
        box=the_box,
        molecules=Molecule(molecule="P", position=[0,0], velocity=[0,0], radius=particle_radius),
        pos_dist=pos_dist,
        v_dist=v_dist,
        collision=True,
        potential="LJ",
        lj_sigma=lj_sigma,
        lj_epsilon=lj_epsilon
    )
    file_prefix_lj = f"v_{v_dist}-{sim_lj.name}_runs_{runs}_{number_of_particles}_particles"
    full_path_lj = os.path.join(output_dir, file_prefix_lj)
    sim_lj.add_molecules("Gas", n=number_of_particles, v_mean=1.0, v_std=0.5)
    sim_lj.run_simulation(total_time, full_path_lj)
