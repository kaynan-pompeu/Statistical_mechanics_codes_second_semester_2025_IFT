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

    def add_molecules(self, molecule, n, v_mean, v_std, color="black"):
        v_dist = self.v_dist 
        pos_dist = self.pos_dist

        positions = self.generate_initial_position(n, dist=pos_dist)
        n_count = len(positions)
        velocities = self.generate_initial_velocity(n_count, sigma_square=v_std, dist=v_dist)
        
        for i in range(n_count):
            m = Molecule(molecule, position=positions[i], velocity=velocities[i], 
                         color=color, mass=1.0, radius=self.particle_radius)
            self.molecules.append(m)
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

    def run_simulation(self, max_time, data_prefix="sim_results"):
            print(f"Starting simulation: {self.name}")
            self.make_matrix()
            self.n_iters = int(np.floor(max_time / self.t_step))
            
            # Pre-allocate memory
            self.x_dynamics = np.zeros((self.num_particles, self.dim, self.n_iters), dtype=np.float32)
            self.v_dynamics = np.zeros((self.num_particles, self.n_iters), dtype=np.float32)
            self.temp_dynamics = np.zeros(self.n_iters)
            self.pressure_dynamics = np.zeros(self.n_iters)
            
            for i in range(self.n_iters):
                self.x_dynamics[:,:,i] = self.positions
                self.v_dynamics[:,i] = np.linalg.norm(self.velocities, axis=1)
                self.temp_dynamics[i] = self.get_temperature()
                
                total_time = (i + 1) * self.t_step
                self.pressure_dynamics[i] = self.wall_momentum / (total_time * self.L)
                
                if i % 200 == 0:
                    print(f"Step:{i:04d} | T:{self.temp_dynamics[i]:.3e} | P:{self.pressure_dynamics[i]:.3e}")
                
                self.update_positions()
            
            # After loop, trigger data saving
            self.save_data(data_prefix)
            return self.pressure_dynamics[-1]

    def save_data(self, prefix):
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
        final_state = pd.DataFrame({
            'final_speed': self.v_dynamics[:, -1],
            'final_pos_x': self.x_dynamics[:, 0, -1],
            'final_pos_y': self.x_dynamics[:, 1, -1]
        })
        final_state.to_csv(f"{prefix}_final_snapshot.csv", index=False)

        # 3. Save Animation Data (NumPy Binary)
        # Saving the full 3D array: (particles, xy, frames)
        # This is the "Second Output" you requested.
        np.save(f"{prefix}_animation_coords.npy", self.x_dynamics)
        
        # Metadata needed for plotting (Box size, radius)
        metadata = {
            'box_dim': self.box.box_dim,
            'shape': self.box.shape,
            'particle_radius': self.particle_radius,
            't_step': self.t_step
        }
        np.save(f"{prefix}_metadata.npy", metadata)
        print("Data export complete.")


time_step = 0.001
particle_radius = 0.001
particle_color = "black"
number_of_particles = 5000 # so far it goes up to 12000 without crashing

the_box = Box(box_dim=[1, 1], shape="square")
sim = Simulation(t_step=time_step, name="Test Sim", box=the_box, molecules=Molecule(molecule="P", position=[0,0], velocity=[0,0], radius=particle_radius), pos_dist="uniform", v_dist="constant", collision=True)

output_dir = "/home/kaynan_pompeu/CAMB2/CAMB-HDS/projects/stat_mec_proj/c_plus_plus_projects"
file_prefix = "sim1_1000_particles_hard_sphere"
full_path = os.path.join(output_dir, file_prefix)
    
sim.add_molecules("Gas", n=number_of_particles, v_mean=1.0, v_std=0.5)
sim.run_simulation(50, full_path) 
