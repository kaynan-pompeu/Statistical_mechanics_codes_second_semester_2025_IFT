#!/usr/bin/env python3
"""Rebuild Lennard-Jones summary figures from exported simulation CSV files.

This script scans a data directory (default: ./LJ_data) for files named like:
  LJ-Verlet_vdist_<dist>_vscale_<factor>xConf_runs_<runs>_<n>_particles_thermo.csv
  LJ-Verlet_vdist_<dist>_vscale_<factor>xConf_runs_<runs>_<n>_particles_final_snapshot.csv

It generates:
  - lj_final_histograms_three_distributions_below_confinement.png
  - lj_final_histograms_three_distributions_above_confinement.png
  - pressure_normalized_lj_below_vs_above_confinement.png

Only figures supported by the available CSV files are produced.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


FILENAME_RE = re.compile(
    r"^LJ-Verlet_vdist_(?P<vdist>[a-zA-Z0-9_]+)"
    r"_vscale_(?P<vscale>[0-9]+(?:\.[0-9]+)?)xConf"
    r"_runs_(?P<runs>[0-9]+)"
    r"_(?P<n_particles>[0-9]+)_particles_(?P<kind>thermo|final_snapshot)\.csv$"
)


@dataclass(frozen=True)
class RunKey:
    vdist: str
    vscale: float
    runs: int
    n_particles: int


@dataclass
class RunFiles:
    thermo: Path | None = None
    final_snapshot: Path | None = None


def read_csv_column(path: Path, column_name: str) -> np.ndarray:
    values: List[float] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or column_name not in reader.fieldnames:
            raise ValueError(f"{path} does not contain required column '{column_name}'.")
        for row in reader:
            values.append(float(row[column_name]))
    return np.asarray(values, dtype=float)


def read_csv_rows(path: Path) -> List[dict]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def discover_runs(data_dir: Path) -> Dict[RunKey, RunFiles]:
    runs: Dict[RunKey, RunFiles] = {}
    for path in data_dir.glob("*.csv"):
        m = FILENAME_RE.match(path.name)
        if not m:
            continue
        key = RunKey(
            vdist=m.group("vdist"),
            vscale=float(m.group("vscale")),
            runs=int(m.group("runs")),
            n_particles=int(m.group("n_particles")),
        )
        entry = runs.setdefault(key, RunFiles())
        kind = m.group("kind")
        if kind == "thermo":
            entry.thermo = path
        elif kind == "final_snapshot":
            entry.final_snapshot = path
    return runs


def pick_best_runs_per_pair(runs: Dict[RunKey, RunFiles]) -> Dict[Tuple[float, str], RunFiles]:
    """Pick one run for each (vscale, vdist), preferring larger N then larger runs."""
    grouped: Dict[Tuple[float, str], List[Tuple[RunKey, RunFiles]]] = {}
    for key, files in runs.items():
        if files.thermo is None or files.final_snapshot is None:
            continue
        grouped.setdefault((key.vscale, key.vdist), []).append((key, files))

    chosen: Dict[Tuple[float, str], RunFiles] = {}
    for pair, entries in grouped.items():
        best_key, best_files = sorted(
            entries,
            key=lambda item: (item[0].n_particles, item[0].runs, item[1].thermo.stat().st_mtime),
            reverse=True,
        )[0]
        chosen[pair] = best_files
        print(
            f"[select] vscale={best_key.vscale:.6g}, vdist={best_key.vdist}, "
            f"N={best_key.n_particles}, runs={best_key.runs}"
        )
    return chosen


def categorize_scales(scales: Iterable[float]) -> Tuple[List[float], List[float]]:
    below = sorted(s for s in set(scales) if s < 1.0)
    above = sorted(s for s in set(scales) if s >= 1.0)
    return below, above


def closest_to_target(values: List[float], target: float) -> float | None:
    if not values:
        return None
    return min(values, key=lambda x: abs(x - target))


def plot_histograms_three_distributions(
    chosen: Dict[Tuple[float, str], RunFiles], vscale: float, output_path: Path
) -> bool:
    ordered_vdists = ["normal", "uniform", "constant"]
    available = [d for d in ordered_vdists if (vscale, d) in chosen]
    if len(available) < 3:
        print(
            f"[skip] {output_path.name}: need all 3 distributions "
            f"(normal, uniform, constant) for vscale={vscale:.6g}."
        )
        return False

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, vdist in zip(axes, ordered_vdists):
        files = chosen[(vscale, vdist)]
        rows = read_csv_rows(files.final_snapshot)
        speeds = np.asarray([float(r["final_speed"]) for r in rows], dtype=float)
        if speeds.size == 0:
            ax.set_title(f"{vdist} (no data)")
            ax.axis("off")
            continue

        # Freedman-Diaconis bins with fallback for stability.
        q75, q25 = np.percentile(speeds, [75, 25])
        iqr = q75 - q25
        if iqr > 0:
            bin_w = 2.0 * iqr / np.cbrt(speeds.size)
            bins = int(math.ceil((speeds.max() - speeds.min()) / max(bin_w, 1e-12)))
            bins = int(np.clip(bins, 25, 80))
        else:
            bins = 40

        ax.hist(
            speeds,
            bins=bins,
            density=True,
            alpha=0.8,
            color="#4C72B0",
            edgecolor="white",
            label="Simulation",
        )

        # 2D Maxwell-Boltzmann speed law (Rayleigh) with sigma estimated from <v^2>.
        sigma_hat = math.sqrt(max(np.mean(speeds * speeds) / 2.0, 1e-16))
        x_max = max(float(np.max(speeds)), 1e-8)
        x = np.linspace(0.0, 1.05 * x_max, 500)
        y = (x / (sigma_hat * sigma_hat)) * np.exp(-(x * x) / (2.0 * sigma_hat * sigma_hat))
        ax.plot(x, y, color="#DD8452", lw=2.0, label=r"Theory: $\phi(c)=c e^{-c^2/2}$")

        n_total = speeds.size
        run_ids = [int(r["run_id"]) for r in rows if "run_id" in r and r["run_id"]]
        if run_ids:
            n_runs = len(set(run_ids))
            n_per_run = n_total // max(n_runs, 1)
        else:
            n_runs = 1
            n_per_run = n_total
        std_sim = float(np.std(speeds, ddof=1)) if n_total > 1 else 0.0
        var_sim = float(np.var(speeds, ddof=1)) if n_total > 1 else 0.0
        std_th = float(sigma_hat * math.sqrt((4.0 - math.pi) / 2.0))
        var_th = float(((4.0 - math.pi) / 2.0) * sigma_hat * sigma_hat)

        ax.set_xlabel("Final speed")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(loc="upper right", frameon=True, fontsize=8)
        ax.text(
            0.98,
            0.72,
            rf"$\mathrm{{init\ dist}}:\ {vdist}$" + "\n"
            + rf"$N_{{\mathrm{{run}}}}={n_per_run},\ N_{{\mathrm{{runs}}}}={n_runs}$" + "\n"
            + rf"$\langle c_{{\mathrm{{sim}}}}\rangle={std_sim:.5g}$" + "\n"
            + rf"$\mathrm{{var}}(c_{{\mathrm{{sim}}}})={var_sim:.5g}$" + "\n"
            + rf"$\langle c_{{\mathrm{{th}}}}\rangle={std_th:.5g}$" + "\n"
            + rf"$\mathrm{{var}}(c_{{\mathrm{{th}}}})={var_th:.5g}$",
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9, "edgecolor": "0.8"},
        )

    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"[write] {output_path}")
    return True


def normalized_pressure_curve(thermo_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    time = read_csv_column(thermo_csv, "time")
    pressure = read_csv_column(thermo_csv, "pressure")
    if pressure.size == 0:
        return time, pressure

    # Normalize by max absolute value to compare shapes across initializations.
    denom = np.max(np.abs(pressure))
    if denom > 0:
        pressure = pressure / denom
    return time, pressure


def plot_pressure_below_vs_above(
    chosen: Dict[Tuple[float, str], RunFiles], below_scale: float | None, above_scale: float | None, output_path: Path
) -> bool:
    if below_scale is None and above_scale is None:
        print(f"[skip] {output_path.name}: no scales available.")
        return False

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    panel_specs = [("Below confinement", below_scale), ("Above confinement", above_scale)]
    colors = {"normal": "#55A868", "uniform": "#C44E52", "constant": "#4C72B0"}
    ordered_vdists = ["normal", "uniform", "constant"]

    any_line = False
    for ax, (title, scale) in zip(axes, panel_specs):
        ax.set_title(title)
        ax.set_xlabel("Time")
        ax.set_ylabel("Normalized pressure")
        ax.grid(alpha=0.25, linewidth=0.6)

        if scale is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        for vdist in ordered_vdists:
            key = (scale, vdist)
            if key not in chosen:
                continue
            t, p_norm = normalized_pressure_curve(chosen[key].thermo)
            if t.size == 0 or p_norm.size == 0:
                continue
            ax.plot(t, p_norm, lw=1.4, color=colors[vdist], label=vdist.capitalize())
            any_line = True
        ax.text(0.98, 0.05, f"vscale={scale:.3g}xConf", ha="right", va="bottom", transform=ax.transAxes)
        if ax.lines:
            ax.legend(frameon=False, fontsize=9)

    if not any_line:
        plt.close(fig)
        print(f"[skip] {output_path.name}: no valid pressure curves.")
        return False

    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"[write] {output_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild LJ summary figures from CSV data.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "LJ_data",
        help="Directory containing LJ CSV outputs.",
    )
    args = parser.parse_args()
    data_dir: Path = args.data_dir

    if not data_dir.exists():
        raise SystemExit(f"Data directory does not exist: {data_dir}")

    runs = discover_runs(data_dir)
    if not runs:
        raise SystemExit(f"No matching LJ CSV files found in: {data_dir}")

    chosen = pick_best_runs_per_pair(runs)
    if not chosen:
        raise SystemExit("Discovered files, but no complete thermo+snapshot pairs were found.")

    scales = [pair[0] for pair in chosen.keys()]
    below_scales, above_scales = categorize_scales(scales)

    below_for_hist = closest_to_target(below_scales, 0.1)
    above_for_hist = closest_to_target(above_scales, 2.0)

    if below_for_hist is not None:
        plot_histograms_three_distributions(
            chosen,
            below_for_hist,
            data_dir / "lj_final_histograms_three_distributions_below_confinement.png",
        )
    else:
        print("[skip] Below-confinement histogram: no vscale < 1 data available.")

    if above_for_hist is not None:
        plot_histograms_three_distributions(
            chosen,
            above_for_hist,
            data_dir / "lj_final_histograms_three_distributions_above_confinement.png",
        )
    else:
        print("[skip] Above-confinement histogram: no vscale >= 1 data available.")

    below_for_pressure = closest_to_target(below_scales, 0.1)
    above_for_pressure = closest_to_target(above_scales, 2.0)
    plot_pressure_below_vs_above(
        chosen,
        below_for_pressure,
        above_for_pressure,
        Path(__file__).resolve().parent / "pressure_normalized_lj_below_vs_above_confinement.png",
    )


if __name__ == "__main__":
    main()
