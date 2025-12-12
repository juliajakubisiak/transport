from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ec_reactor.model import (
    PhysicalParams,
    ReactorParams,
    faradaic_flux,
    make_grid,
    reynolds_number,
    solve_species_steady,
    velocity_profile,
)


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
RESULTS_DIR = ROOT / "results"


def _ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _outlet_flux_profile(grid, params, C) -> np.ndarray:
    vx = velocity_profile(params.v_areal, params.H, grid.y)
    return vx * C[:, -1]


def best_split_from_outlet_profiles(
    grid,
    H: float,
    h_min: float,
    flux_out_top_species: np.ndarray,
    flux_out_bottom_species: np.ndarray,
) -> Dict[str, float]:
    """Pick outlet split (h1,h2) that maximizes min collection efficiency.

    We choose a split location y_split such that bottom branch is y <= y_split
    and top branch is y >= y_split.

    - CO is intended for bottom branch.
    - Cl2 is intended for top branch.

    Returns dict with h1, h2, split_y, CO_eff, Cl2_eff.
    """
    y = grid.y

    # Monotone cumulative trapezoid integral from bottom to each y
    def cumtrapz(f: np.ndarray) -> np.ndarray:
        # returns same length as y; cum[0]=0
        cum = np.zeros_like(f, dtype=float)
        dy = np.diff(y)
        cum[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * dy)
        return cum

    CO_cum = cumtrapz(flux_out_bottom_species)
    Cl2_cum = cumtrapz(flux_out_top_species)

    CO_total = CO_cum[-1]
    Cl2_total = Cl2_cum[-1]

    # If nothing produced, efficiencies are undefined; return a neutral split
    if CO_total <= 0 or Cl2_total <= 0:
        h1 = H / 2
        return {
            "h1": h1,
            "h2": H - h1,
            "split_y": H / 2 - h1,
            "CO_eff": 0.0,
            "Cl2_eff": 0.0,
        }

    y_lo = -H / 2 + h_min
    y_hi = H / 2 - h_min

    y_splits = np.linspace(y_lo, y_hi, 201)

    best = None
    for y_split in y_splits:
        # bottom integral is cumulative at y_split
        CO_bottom = float(np.interp(y_split, y, CO_cum))
        Cl2_bottom = float(np.interp(y_split, y, Cl2_cum))

        CO_top = CO_total - CO_bottom
        Cl2_top = Cl2_total - Cl2_bottom

        CO_eff = CO_bottom / CO_total
        Cl2_eff = Cl2_top / Cl2_total

        h2 = y_split - (-H / 2)
        h1 = H - h2

        if h1 < h_min or h2 < h_min:
            continue

        score = min(CO_eff, Cl2_eff)
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "h1": h1,
                "h2": h2,
                "split_y": y_split,
                "CO_eff": CO_eff,
                "Cl2_eff": Cl2_eff,
            }

    assert best is not None
    best.pop("score")
    return best


def solve_design(
    L: float,
    H: float,
    v_areal: float,
    j: float,
    Nx: int,
    Ny: int,
    phys: PhysicalParams,
) -> Dict[str, object]:
    """Solve for the fields (independent of outlet split) and compute best split."""

    # Use a placeholder h1; fields do not depend on split.
    params = ReactorParams(L=L, H=H, v_areal=v_areal, j=j, h1=H / 2)
    grid = make_grid(L, H, Nx=Nx, Ny=Ny)

    N = faradaic_flux(j, phys)

    C_Cl2 = solve_species_steady(
        params=params,
        phys=phys,
        grid=grid,
        D=phys.D_Cl2,
        C_in=phys.C_Cl2_in,
        flux_top=N,
        flux_bottom=0.0,
    )
    C_CO = solve_species_steady(
        params=params,
        phys=phys,
        grid=grid,
        D=phys.D_CO,
        C_in=phys.C_CO_in,
        flux_top=0.0,
        flux_bottom=N,
    )
    C_CO2 = solve_species_steady(
        params=params,
        phys=phys,
        grid=grid,
        D=phys.D_CO2,
        C_in=phys.C_CO2_in,
        flux_top=0.0,
        flux_bottom=-N,
    )

    # Best outlet split based on outlet convective flux profiles
    h_min = 10e-6

    Cl2_flux_out = _outlet_flux_profile(grid, params, C_Cl2)
    CO_flux_out = _outlet_flux_profile(grid, params, C_CO)

    split = best_split_from_outlet_profiles(
        grid=grid,
        H=H,
        h_min=h_min,
        flux_out_top_species=Cl2_flux_out,
        flux_out_bottom_species=CO_flux_out,
    )

    # Update params with chosen split (for reporting/constraints)
    params_best = ReactorParams(L=L, H=H, v_areal=v_areal, j=j, h1=float(split["h1"]))

    # Metrics
    Re = float(reynolds_number(params_best, phys))
    prod = float(N * L)  # mol/(m*s), per unit depth

    CO2_in_molar = v_areal * phys.C_CO2_in
    conversion = prod / CO2_in_molar if CO2_in_molar > 0 else 0.0

    min_CO2 = float(np.min(C_CO2))
    min_CO = float(np.min(C_CO))
    min_Cl2 = float(np.min(C_Cl2))

    constraints = {
        "L < 1 m": L < 1.0,
        "H < 1 mm": H < 1.0e-3,
        "Re < 1000": Re < 1000.0,
        "h1 > 10 um": params_best.h1 > 10e-6,
        "h2 > 10 um": params_best.h2 > 10e-6,
        "CO2 >= 0": min_CO2 >= -1e-12,
        "CO >= 0": min_CO >= -1e-12,
        "Cl2 >= 0": min_Cl2 >= -1e-12,
        "Cl2 eff >= 0.95": float(split["Cl2_eff"]) >= 0.95,
        "CO eff >= 0.95": float(split["CO_eff"]) >= 0.95,
    }

    return {
        "params": params_best,
        "Re": Re,
        "prod_CO": prod,
        "prod_Cl2": prod,
        "CO_eff": float(split["CO_eff"]),
        "Cl2_eff": float(split["Cl2_eff"]),
        "conversion_CO2": float(conversion),
        "min_CO2": min_CO2,
        "min_CO": min_CO,
        "min_Cl2": min_Cl2,
        "constraints": constraints,
        "feasible": bool(all(constraints.values())),
        "grid": grid,
        "C_Cl2": C_Cl2,
        "C_CO": C_CO,
        "C_CO2": C_CO2,
    }


def plot_concentration_fields(tag: str, sol: Dict[str, object]) -> None:
    grid = sol["grid"]
    C_Cl2 = sol["C_Cl2"]
    C_CO = sol["C_CO"]
    C_CO2 = sol["C_CO2"]

    x_mm = grid.X * 1e3
    y_mm = grid.Y * 1e3

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)

    for ax, C, title, cmap in [
        (axes[0], C_Cl2, "Cl$_2$ concentration [mol/m$^3$]", "Reds"),
        (axes[1], C_CO, "CO concentration [mol/m$^3$]", "Blues"),
        (axes[2], C_CO2, "CO$_2$ concentration [mol/m$^3$]", "Greens"),
    ]:
        im = ax.contourf(x_mm, y_mm, C, levels=40, cmap=cmap)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title(title)
        plt.colorbar(im, ax=ax)

    fig_path = FIG_DIR / f"fields_{tag}.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def plot_sweep(df: pd.DataFrame, xcol: str, tag: str) -> None:
    fig, ax1 = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)

    ax1.plot(df[xcol], df["prod_CO"], "k-", label="Production (CO and Cl$_2$)")
    ax1.set_xlabel(xcol)
    ax1.set_ylabel("Production [mol/(m·s)]")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(df[xcol], df["CO_eff"], "b--", label="CO eff")
    ax2.plot(df[xcol], df["Cl2_eff"], "r--", label="Cl$_2$ eff")
    ax2.set_ylabel("Collection efficiency")
    ax2.set_ylim(0.0, 1.0)

    # Combined legend
    lines, labels = [], []
    for ax in (ax1, ax2):
        l, lab = ax.get_legend_handles_labels()
        lines += l
        labels += lab
    ax1.legend(lines, labels, loc="lower right")

    fig_path = FIG_DIR / f"sweep_{tag}.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def run() -> None:
    _ensure_dirs()

    phys = PhysicalParams()

    # ------------------------
    # Base case (physically reasonable)
    # ------------------------
    base = dict(
        L=0.02,
        H=9.5e-4,
        v_areal=1.5e-6,
        j=32.0,
    )

    base_sol = solve_design(**base, Nx=81, Ny=81, phys=phys)
    plot_concentration_fields("base", base_sol)

    # ------------------------
    # Parameter sweeps around base
    # ------------------------
    sweeps: Dict[str, np.ndarray] = {
        "L": np.linspace(0.005, 0.08, 9),
        "H": np.linspace(2.0e-4, 9.9e-4, 9),
        "v_areal": np.geomspace(3e-7, 8e-6, 9),
        "j": np.linspace(5.0, 120.0, 9),
    }

    sweep_rows = []
    for name, values in sweeps.items():
        for val in values:
            design = base.copy()
            design[name] = float(val)
            sol = solve_design(**design, Nx=61, Ny=61, phys=phys)

            p = sol["params"]
            sweep_rows.append(
                {
                    "sweep": name,
                    name: float(val),
                    "L": p.L,
                    "H": p.H,
                    "v_areal": p.v_areal,
                    "j": p.j,
                    "h1": p.h1,
                    "h2": p.h2,
                    "Re": sol["Re"],
                    "prod_CO": sol["prod_CO"],
                    "CO_eff": sol["CO_eff"],
                    "Cl2_eff": sol["Cl2_eff"],
                    "conversion_CO2": sol["conversion_CO2"],
                    "min_CO2": sol["min_CO2"],
                    "feasible": sol["feasible"],
                }
            )

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(RESULTS_DIR / "sweeps.csv", index=False)

    for name in sweeps.keys():
        df = sweep_df[sweep_df["sweep"] == name].sort_values(name)
        plot_sweep(df, xcol=name, tag=name)

    # ------------------------
    # Constrained search for optimal design
    # ------------------------
    rng = np.random.default_rng(7)

    def vmax_v_from_Re(L: float, H: float) -> float:
        # v_max allowed by Re<1000
        return 1000.0 * H * phys.mu / (phys.rho * L)

    best = None
    rows = []

    # Practical lower bound on L to avoid trivial L->0 solutions.
    L_min = 5e-3

    # Seed the search with the (feasible) base case so we always have a fallback.
    if base_sol["feasible"]:
        best = {"obj": float(base_sol["prod_CO"]), "sol": base_sol}

    for _ in range(600):
        L = float(10 ** rng.uniform(np.log10(L_min), np.log10(1.0)))
        H = float(rng.uniform(2.0e-4, 9.9e-4))

        v_max = vmax_v_from_Re(L, H)
        v_areal = float(rng.uniform(0.2 * v_max, 0.95 * v_max))

        # Choose j with a strong bias toward values that avoid local CO2 depletion.
        # Overall CO2 availability provides a loose upper bound:
        #   j*L/(nF) <= v*C_in  =>  j <= (nF) v C_in / L
        # but local wall depletion can be more restrictive, so we keep j well below this.
        j_cap_from_CO2 = float(0.9 * (phys.n * phys.F) * v_areal * phys.C_CO2_in / L)
        j_cap = float(min(200.0, 0.25 * j_cap_from_CO2))
        j = float(rng.uniform(5.0, max(5.0, j_cap)))

        sol = solve_design(L=L, H=H, v_areal=v_areal, j=j, Nx=51, Ny=51, phys=phys)
        p = sol["params"]

        obj = float(sol["prod_CO"])

        row = {
            "L": p.L,
            "H": p.H,
            "v_areal": p.v_areal,
            "j": p.j,
            "h1": p.h1,
            "h2": p.h2,
            "Re": sol["Re"],
            "prod_CO": sol["prod_CO"],
            "CO_eff": sol["CO_eff"],
            "Cl2_eff": sol["Cl2_eff"],
            "conversion_CO2": sol["conversion_CO2"],
            "min_CO2": sol["min_CO2"],
            "feasible": sol["feasible"],
        }
        rows.append(row)

        if sol["feasible"] and (best is None or obj > best["obj"]):
            best = {"obj": obj, "sol": sol}

    opt_df = pd.DataFrame(rows)
    opt_df.to_csv(RESULTS_DIR / "random_search.csv", index=False)

    if best is None:
        raise RuntimeError("No feasible design found (unexpected).")

    opt_sol = solve_design(
        L=best["sol"]["params"].L,
        H=best["sol"]["params"].H,
        v_areal=best["sol"]["params"].v_areal,
        j=best["sol"]["params"].j,
        Nx=101,
        Ny=101,
        phys=phys,
    )
    plot_concentration_fields("optimal", opt_sol)

    # Save summary JSON
    summary = {
        "base": {
            **base,
            "chosen_h1": float(base_sol["params"].h1),
            "chosen_h2": float(base_sol["params"].h2),
            "prod": float(base_sol["prod_CO"]),
            "CO_eff": float(base_sol["CO_eff"]),
            "Cl2_eff": float(base_sol["Cl2_eff"]),
            "Re": float(base_sol["Re"]),
            "min_CO2": float(base_sol["min_CO2"]),
            "conversion_CO2": float(base_sol["conversion_CO2"]),
        },
        "optimal": {
            **asdict(opt_sol["params"]),
            "prod": float(opt_sol["prod_CO"]),
            "CO_eff": float(opt_sol["CO_eff"]),
            "Cl2_eff": float(opt_sol["Cl2_eff"]),
            "Re": float(opt_sol["Re"]),
            "min_CO2": float(opt_sol["min_CO2"]),
            "conversion_CO2": float(opt_sol["conversion_CO2"]),
        },
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print("Base case:")
    print(summary["base"])
    print("\nOptimal:")
    print(summary["optimal"])


if __name__ == "__main__":
    run()
