import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Ellipse, Rectangle, Circle
from pathlib import Path

class DataVisualizer:
    def __init__(self, data_prefix, use_helium='True'):
        self.prefix = str(Path(data_prefix))
        self.use_helium = str(use_helium).lower() == 'true'
        # Load the data files
        self.thermo_df = pd.read_csv(f"{data_prefix}_thermo.csv")
        self.snapshot_df = pd.read_csv(f"{data_prefix}_final_snapshot.csv")
        self.metadata = self._load_metadata(f"{data_prefix}_metadata.npy")
        # Full animation coordinates (loaded only if needed to save RAM)
        self.coords = None 

    @staticmethod
    def _load_metadata(metadata_path):
        raw = np.load(metadata_path, allow_pickle=True)

        if isinstance(raw, np.ndarray) and raw.dtype == object and raw.shape == ():
            meta = raw.item()
            if isinstance(meta, dict):
                return meta

        if isinstance(raw, np.ndarray) and raw.ndim == 1 and raw.size >= 4:
            return {
                "box_dim": [float(raw[0]), float(raw[1])],
                "shape": "square",
                "particle_radius": float(raw[2]),
                "t_step": float(raw[3]),
                "runs": int(raw[4]) if raw.size > 4 else 1,
            }

        raise ValueError(f"Unsupported metadata format in {metadata_path}")

    def plot_for_paper(self):
        """Single figure for paper: histogram + normalized pressure, no title."""
        speeds = self.snapshot_df['final_speed'].to_numpy(dtype=float)
        if speeds.size == 0:
            raise ValueError("Final snapshot is empty; cannot build velocity distribution.")
        T_final_thermo = float(self.thermo_df['temperature'].iloc[-1]) if len(self.thermo_df) else 1.0
        T_from_snapshot = 0.5 * np.mean(speeds**2)
        T_sat = T_from_snapshot if not np.isclose(T_from_snapshot, 0.0) else (
            T_final_thermo if not np.isclose(T_final_thermo, 0.0) else 1.0
        )
        P_final = float(self.thermo_df['pressure'].iloc[-1]) if len(self.thermo_df) else 1.0
        P_sat = P_final if not np.isclose(P_final, 0.0) else 1.0

        time = self.thermo_df['time'].to_numpy(dtype=float)
        pressure = self.thermo_df['pressure'].to_numpy(dtype=float)
        pressure_norm = pressure / P_sat

        # Optional display conversion using helium and user-assumed length scale:
        # 1 simulation length unit = 1 mm.
        # v0 is set to a representative helium thermal speed scale.
        k_b = 1.380649e-23
        m_he = 6.64e-27
        l0_m = 1.0e-3
        v0_m_s = 1.2e3
        t0_s = l0_m / v0_m_s

        if self.use_helium:
            time_plot = time * t0_s * 1.0e3
            time_label = r'Time $t$ [ms]'
            e0_j = m_he * v0_m_s * v0_m_s
            t_sat_si_k = T_sat * e0_j / k_b
            # 2D pressure unit (force per length): [N/m] = kg/s^2
            p_unit_si = m_he / (t0_s * t0_s)
            p_sat_si_n_per_m = P_sat * p_unit_si
        else:
            time_plot = time
            time_label = r'Time $t$'
            t_sat_si_k = None
            p_sat_si_n_per_m = None

        fig, (ax_hist, ax_tp) = plt.subplots(1, 2, figsize=(13.2, 5.2))
        c_scale = np.sqrt(T_sat)
        speeds_reduced = speeds / c_scale
        
        # Calculate simulated moments of reduced speed c = v/sqrt(T_sat)
        c_mean_sim = np.mean(speeds_reduced)
        c2_mean_sim = np.mean(speeds_reduced**2)
        c_var_sim = np.var(speeds_reduced)

        # Theoretical moments for reduced 2D speed (Rayleigh with sigma=1)
        c_mean_theo = np.sqrt(np.pi / 2.0)
        c2_mean_theo = 2.0
        c_var_theo = (4.0 - np.pi) / 2.0

        # Plot normalized histogram of reduced speed
        ax_hist.hist(
            speeds_reduced,
            bins=60,
            density=True,
            alpha=0.5,
            color='#4C78A8',
            edgecolor='black',
            label=r'$\phi_{\mathrm{sim}}(c)$'
        )
        
        # Overlay normalized theoretical PDF for c
        c_range = np.linspace(0, max(3.5, speeds_reduced.max() * 1.1), 200)
        rayleigh_pdf_reduced = c_range * np.exp(-0.5 * c_range**2)
        ax_hist.plot(c_range, rayleigh_pdf_reduced, color='#F58518', lw=2.5, label=r'$\phi_{\mathrm{MB}}(c)=c\,e^{-c^2/2}$')
        ax_hist.set_xlabel(r'Reduced Speed $c=v/\sqrt{T_{\mathrm{sat}}}$')
        ax_hist.set_ylabel(r'Normalized PDF $\phi(c)$')
        ax_hist.grid(True, alpha=0.3)
        ax_hist.legend(loc='upper right', frameon=True)

        # Pressure evolution only (normalized)
        ax_tp.plot(time_plot, pressure_norm, color='#4C78A8', lw=2.0, label=r'$P/P_{\mathrm{sat}}$')
        ax_tp.set_xlabel(time_label)
        ax_tp.set_ylim(0, 1.5)
        ax_tp.set_ylabel(r'Normalized Pressure $P/P_{\mathrm{sat}}$', color='#4C78A8')
        ax_tp.tick_params(axis='y', labelcolor='#4C78A8')
        ax_tp.grid(True, alpha=0.3)
        ax_tp.legend(loc='lower left', frameon=True)

        # Thermalization marker: first time at which smoothed pressure stays near saturation.
        n_pts = len(pressure_norm)
        win = max(20, n_pts // 20) if n_pts > 0 else 1
        smooth = pd.Series(pressure_norm).rolling(window=win, min_periods=1).mean().to_numpy()
        tol = 0.03
        stable_len = max(20, n_pts // 15) if n_pts > 0 else 1
        thermal_idx = 0
        for i in range(max(0, n_pts - stable_len)):
                segment = smooth[i:i + stable_len]
                if np.all(np.abs(segment - 1.0) <= tol):
                    thermal_idx = i
                    break
        t_thermal = time_plot[thermal_idx] if n_pts > 0 else 0.0
        ax_tp.axvline(t_thermal, color='#F58518', linestyle='--', lw=1.8)
        if n_pts > 0:
            ax_tp.axvspan(t_thermal, time_plot[-1], color='#F58518', alpha=0.10)
        if self.use_helium:
            t_sat_text = rf'$T_{{\mathrm{{sat}}}}={t_sat_si_k:.3e}\ \mathrm{{K}}$'
        else:
            t_sat_text = r'$T_{\mathrm{sat}}[\mathrm{K}]:\ \mathrm{set}\ \mathrm{use\_helium=True}$'

        runs = int(self.metadata.get("runs", 1))
        if "run_id" in self.snapshot_df.columns and runs > 0:
            n_particles = int(len(self.snapshot_df) / runs)
        else:
            n_particles = int(len(self.snapshot_df))
        if "init_v_dist" in self.snapshot_df.columns and len(self.snapshot_df) > 0:
            v_dist = str(self.snapshot_df["init_v_dist"].iloc[0])
        else:
            v_dist = str(self.metadata.get("v_dist", "unknown"))
        collision = self.metadata.get("collision", "unknown")

        info_lines = [
            rf'$N={n_particles}$',
            rf'$N_{{\mathrm{{runs}}}}={runs}$',
            rf'$v_0\ \mathrm{{dist.}}={v_dist}$',
            rf'$\mathrm{{collision}}={collision}$',
            rf'$t_{{\mathrm{{therm}}}}={t_thermal:.3g}$',
            t_sat_text,
            rf'$\langle c\rangle_{{\mathrm{{sim}}}}={c_mean_sim:.4f}$',
            rf'$\langle c\rangle_{{\mathrm{{MB}}}}={c_mean_theo:.4f}$',
            rf'$\mathrm{{Var}}_{{\mathrm{{sim}}}}(c)={c_var_sim:.4f}$',
            rf'$\mathrm{{Var}}_{{\mathrm{{MB}}}}(c)={c_var_theo:.4f}$',
        ]
        if self.use_helium:
            info_lines.extend([
                rf'$P_{{\mathrm{{sat}},2D}}={p_sat_si_n_per_m:.3e}\ \mathrm{{N/m}}$',
                r'$(m_0=m_{\mathrm{He}},\ L_0=1\,\mathrm{mm},\ v_0=1.2\times10^3\,\mathrm{m/s})$',
            ])
        info_text = '\n'.join(info_lines)
        ax_tp.text(
            0.98, 0.02, info_text,
            transform=ax_tp.transAxes,
            ha='right', va='bottom', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='0.5', alpha=0.95)
        )

        identifiers = f"{Path(self.prefix).name}_{v_dist}_N{n_particles}_runs{runs}"
        out_file = Path(self.prefix).parent / f"dists_for_paper_{identifiers}.png"
        plt.tight_layout(rect=(0, 0.12, 1, 1))
        plt.savefig(out_file, dpi=300)
        print(f"Saved figure to {out_file}")
        plt.show()

    def make_animation(self, filename="simulation.mp4", fps=30):
        """Loads coordinates and generates the MP4 animation."""
        print("Loading coordinate data for animation...")
        self.coords = np.load(f"{self.prefix}_animation_coords.npy")
        
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111)
        
        # Draw Box
        dim = np.asarray(self.metadata['box_dim'], dtype=float)
        if self.metadata['shape'] == 'square':
            lower_left = (-dim / 2.0).tolist()
            patch = Rectangle(lower_left, dim[0], dim[1], fill=False, color='black', lw=2)
        else:
            patch = Circle((0, 0), dim[0], fill=False, color='black', lw=2)
        ax.add_patch(patch)
        
        # Setup scatter plot
        scat = ax.scatter([], [], s=0.5, color='blue') # Small s for high particle counts
        
        def init():
            ax.set_xlim(-dim[0]*0.6, dim[0]*0.6)
            ax.set_ylim(-dim[1]*0.6, dim[1]*0.6)
            return scat,

        def update(frame):
            # x_dynamics shape is (particles, xy, frames)
            scat.set_offsets(self.coords[:, :, frame])
            return scat,

        # Skip frames to speed up animation generation (render every 5th frame)
        frames_to_render = range(0, self.coords.shape[2], 5)
        anim = FuncAnimation(fig, update, frames=frames_to_render, 
                             init_func=init, blit=True)
        
        print(f"Saving animation to {filename}...")
        anim.save(filename, writer='ffmpeg', fps=fps)
        plt.close()

# --- Usage ---
if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    path_prefix = str(base_dir / "LJ-Verlet_vdist_normal_vscale_2.000000xConf_runs_10_500_particles")
    
    viz = DataVisualizer(path_prefix, use_helium='True')
    viz.plot_for_paper()
    viz.make_animation(f'{path_prefix}_video.mp4', fps=30)
