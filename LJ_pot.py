import numpy as np
import matplotlib.pyplot as plt


def lennard_jones_potential(r_m, sigma_m, epsilon_j):
    sr6 = (sigma_m / r_m) ** 6
    return 4.0 * epsilon_j * (sr6 * sr6 - sr6)


if __name__ == "__main__":
    # Requested helium-like parameters
    sigma_nm = 0.27
    epsilon_j = 4.91e-21
    e_charge = 1.602176634e-19

    sigma_m = sigma_nm * 1e-9
    epsilon_ev = epsilon_j / e_charge

    r_nm = np.linspace(0.20, 1.60, 800)
    r_m = r_nm * 1e-9
    v_ev = lennard_jones_potential(r_m, sigma_m, epsilon_j) / e_charge

    r_min_nm = (2.0 ** (1.0 / 6.0)) * sigma_nm

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(r_nm, v_ev, color="#1f77b4", lw=2.2, label=r"$V_{\mathrm{LJ}}(r)$")
    ax.axhline(0.0, color="black", lw=1.0, alpha=0.6)
    ax.axvline(sigma_nm, color="#ff7f0e", ls="--", lw=1.4, label=rf"$\sigma={sigma_nm:.2f}\,\mathrm{{nm}}$")
    ax.axvline(r_min_nm, color="#2ca02c", ls="--", lw=1.4, label=rf"$r_{{\min}}=2^{{1/6}}\sigma={r_min_nm:.3f}\,\mathrm{{nm}}$")

    ax.set_xlabel(r"$r\;[\mathrm{nm}]$")
    ax.set_ylabel(r"$V_{\mathrm{LJ}}(r)\;[\mathrm{eV}]$")
    ax.set_title(
        rf"Lennard-Jones Potential ($\epsilon={epsilon_ev:.4f}\,\mathrm{{eV}},\ \sigma={sigma_nm:.2f}\,\mathrm{{nm}}$)"
    )
    ax.grid(True, alpha=0.25)
    ax.set_ylim(min(v_ev.min(), -1.5 * epsilon_ev), max(0.08, 0.02))
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig("lj_potential_eV_sigma_0p27nm.png", dpi=220)
    plt.show()
