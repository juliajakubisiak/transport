#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Membrane-less electrochemical reactor: steady 2D model + split optimization.

This matches the assignment definitions:
- Steady advection–diffusion: D( C_xx + C_yy ) - v_x(y) C_x = 0
- Parabolic flow: v_x = v_max (1 - (2y/H)^2), y=0 at channel center
- Faradaic wall flux: N = j/(nF)
- Collection efficiencies from velocity-weighted outlet molar flows
- Reynolds number per prompt: Re = rho * v_areal * L / (H * mu)

Outputs:
- Base-case 2D fields
- One-at-a-time sweeps
- A constrained random search for an improved design

Dependencies: numpy, scipy, matplotlib, pandas
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


# =========================
# Parameters
# =========================

@dataclass(frozen=True)
class PhysicalParams:
    # Diffusion coefficients in water (m^2/s)
    D_Cl2: float = 1.2e-9
    D_CO: float = 2.0e-9
    D_CO2: float = 2.0e-9

    F: float = 96485.0
    n: int = 2

    rho: float = 1000.0
    mu: float = 1.0e-3

    # Inlet concentrations (mol/m^3)
    C_CO2_in: float = 30.0
    C_CO_in: float = 0.0
    C_Cl2_in: float = 0.0


@dataclass(frozen=True)
class ReactorParams:
    L: float
    H: float
    v_areal: float  # m^2/s
    j: float        # A/m^2
    h1: float       # top outlet height (m)

    @property
    def h2(self) -> float:
        return self.H - self.h1


@dataclass(frozen=True)
class Grid:
    x: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dx: float
    dy: float


def make_grid(L: float, H: float, Nx: int, Ny: int) -> Grid:
    x = np.linspace(0.0, L, Nx)
    y = np.linspace(-H / 2.0, H / 2.0, Ny)
    X, Y = np.meshgrid(x, y)
    return Grid(x=x, y=y, X=X, Y=Y, dx=x[1] - x[0], dy=y[1] - y[0])


def v_profile(v_areal: float, H: float, y: np.ndarray) -> np.ndarray:
    # v = ∫ v_x dy = (2/3) v_max H  => v_max = 3v/(2H)
    v_max = 3.0 * v_areal / (2.0 * H)
    return v_max * (1.0 - (2.0 * y / H) ** 2)


def faradaic_flux(j: float, phys: PhysicalParams) -> float:
    return j / (phys.n * phys.F)


def reynolds(params: ReactorParams, phys: PhysicalParams) -> float:
    # Prompt definition (uses areal flowrate v, units m^2/s)
    return phys.rho * params.v_areal * params.L / (params.H * phys.mu)


# =========================
# Steady PDE solve
# =========================

def solve_species_steady(
    params: ReactorParams,
    phys: PhysicalParams,
    grid: Grid,
    D: float,
    C_in: float,
    flux_top: float,
    flux_bottom: float,
) -> np.ndarray:
    """Solve D( C_xx + C_yy ) - v(y) C_x = 0 with flux BCs at walls.

    Wall BCs (inward normal into fluid):
    - bottom y=-H/2: -D * dC/dy = flux_bottom
    - top y=+H/2:   +D * dC/dy = flux_top

    We eliminate the wall nodes and solve for interior y nodes only.
    """
    Nx = grid.x.size
    Ny_full = grid.y.size
    if Ny_full < 3:
        raise ValueError("Ny must be >= 3")

    Ny_int = Ny_full - 2
    dx, dy = grid.dx, grid.dy
    vy = v_profile(params.v_areal, params.H, grid.y)

    def idx(i: int, j_int: int) -> int:
        return i * Ny_int + j_int

    A = lil_matrix((Nx * Ny_int, Nx * Ny_int), dtype=float)
    b = np.zeros(Nx * Ny_int, dtype=float)

    for i in range(Nx):
        for j_int in range(Ny_int):
            j = j_int + 1  # map to full y
            p = idx(i, j_int)

            # inlet
            if i == 0:
                A[p, p] = 1.0
                b[p] = C_in
                continue

            # outlet: zero gradient
            if i == Nx - 1:
                A[p, p] = 1.0
                A[p, idx(i - 1, j_int)] = -1.0
                b[p] = 0.0
                continue

            vj = vy[j]

            # x-direction (upwind, vj>=0): D*C_xx - v*C_x = 0
            Apxp = D / dx**2
            Apxm = (D / dx**2) + (vj / dx)
            Ap_x = (-2.0 * D / dx**2) - (vj / dx)

            # y-direction + wall elimination
            if j_int == 0:
                # adjacent to bottom wall (full j=1)
                # C_wall = C1 + (flux_bottom*dy/D)
                # y laplacian at j=1 => D*(C2 - C1)/dy^2 + flux_bottom/dy
                Ap_y = -D / dy**2
                Apyp = D / dy**2
                rhs = -flux_bottom / dy

                A[p, p] = Ap_x + Ap_y
                A[p, idx(i + 1, j_int)] = Apxp
                A[p, idx(i - 1, j_int)] = Apxm
                A[p, idx(i, j_int + 1)] = Apyp
                b[p] = rhs
                continue

            if j_int == Ny_int - 1:
                # adjacent to top wall (full j=Ny_full-2)
                # C_wall = C_{Ny-2} + (flux_top*dy/D)
                # y laplacian => D*(C_{Ny-3} - C_{Ny-2})/dy^2 + flux_top/dy
                Ap_y = -D / dy**2
                Apym = D / dy**2
                rhs = -flux_top / dy

                A[p, p] = Ap_x + Ap_y
                A[p, idx(i + 1, j_int)] = Apxp
                A[p, idx(i - 1, j_int)] = Apxm
                A[p, idx(i, j_int - 1)] = Apym
                b[p] = rhs
                continue

            # interior y
            Ap_y = -2.0 * D / dy**2
            Apyp = D / dy**2
            Apym = D / dy**2

            A[p, p] = Ap_x + Ap_y
            A[p, idx(i + 1, j_int)] = Apxp
            A[p, idx(i - 1, j_int)] = Apxm
            A[p, idx(i, j_int + 1)] = Apyp
            A[p, idx(i, j_int - 1)] = Apym
            b[p] = 0.0

    C_int = spsolve(A.tocsr(), b).reshape((Nx, Ny_int)).T  # (Ny_int, Nx)

    C = np.zeros((Ny_full, Nx), dtype=float)
    C[1:-1, :] = C_int
    C[0, :] = C[1, :] + (flux_bottom * dy / D)
    C[-1, :] = C[-2, :] + (flux_top * dy / D)
    C[:, 0] = C_in
    return C


# =========================
# Outlet split optimization
# =========================

def outlet_flux(grid: Grid, params: ReactorParams, C: np.ndarray) -> np.ndarray:
    return v_profile(params.v_areal, params.H, grid.y) * C[:, -1]


def best_split(grid: Grid, H: float, h_min: float, Cl2_out: np.ndarray, CO_out: np.ndarray) -> Dict[str, float]:
    y = grid.y

    def cumtrapz(f: np.ndarray) -> np.ndarray:
        cum = np.zeros_like(f)
        dy = np.diff(y)
        cum[1:] = np.cumsum(0.5 * (f[:-1] + f[1:]) * dy)
        return cum

    CO_cum = cumtrapz(CO_out)
    Cl2_cum = cumtrapz(Cl2_out)
    CO_total = float(CO_cum[-1])
    Cl2_total = float(Cl2_cum[-1])

    if CO_total <= 0 or Cl2_total <= 0:
        return {"h1": H / 2, "h2": H / 2, "split_y": 0.0, "CO_eff": 0.0, "Cl2_eff": 0.0}

    y_lo = -H / 2 + h_min
    y_hi = H / 2 - h_min

    best_row = None
    for y_split in np.linspace(y_lo, y_hi, 301):
        CO_bottom = float(np.interp(y_split, y, CO_cum))
        Cl2_bottom = float(np.interp(y_split, y, Cl2_cum))

        CO_eff = CO_bottom / CO_total
        Cl2_eff = (Cl2_total - Cl2_bottom) / Cl2_total

        h2 = y_split - (-H / 2)
        h1 = H - h2
        if h1 < h_min or h2 < h_min:
            continue

        score = min(CO_eff, Cl2_eff)
        if best_row is None or score > best_row["score"]:
            best_row = {
                "score": score,
                "h1": float(h1),
                "h2": float(h2),
                "split_y": float(y_split),
                "CO_eff": float(CO_eff),
                "Cl2_eff": float(Cl2_eff),
            }

    assert best_row is not None
    best_row.pop("score")
    return best_row


# =========================
# Design solve + reporting
# =========================

def solve_design(L: float, H: float, v_areal: float, j: float, Nx: int, Ny: int, phys: PhysicalParams) -> Dict[str, object]:
    grid = make_grid(L, H, Nx, Ny)

    # fields independent of split; use placeholder
    params0 = ReactorParams(L=L, H=H, v_areal=v_areal, j=j, h1=H / 2)
    N = faradaic_flux(j, phys)

    C_Cl2 = solve_species_steady(params0, phys, grid, phys.D_Cl2, phys.C_Cl2_in, flux_top=N, flux_bottom=0.0)
    C_CO = solve_species_steady(params0, phys, grid, phys.D_CO, phys.C_CO_in, flux_top=0.0, flux_bottom=N)
    C_CO2 = solve_species_steady(params0, phys, grid, phys.D_CO2, phys.C_CO2_in, flux_top=0.0, flux_bottom=-N)

    split = best_split(
        grid=grid,
        H=H,
        h_min=10e-6,
        Cl2_out=outlet_flux(grid, params0, C_Cl2),
        CO_out=outlet_flux(grid, params0, C_CO),
    )

    params = ReactorParams(L=L, H=H, v_areal=v_areal, j=j, h1=float(split["h1"]))

    # velocity-weighted outlet molar flows (mol/(m*s))
    vx = v_profile(v_areal, H, grid.y)
    Cl2_flow = float(np.trapezoid(vx * C_Cl2[:, -1], grid.y))
    CO_flow = float(np.trapezoid(vx * C_CO[:, -1], grid.y))
    CO2_in = v_areal * phys.C_CO2_in
    CO2_out = float(np.trapezoid(vx * C_CO2[:, -1], grid.y))
    CO2_consumed = float(CO2_in - CO2_out)

    theory_prod = float(N * L)
    Re = float(reynolds(params, phys))

    min_CO2 = float(np.min(C_CO2))
    min_CO = float(np.min(C_CO))
    min_Cl2 = float(np.min(C_Cl2))

    constraints = {
        "L < 1 m": L < 1.0,
        "H < 1 mm": H < 1.0e-3,
        "Re < 1000": Re < 1000.0,
        "h1 > 10 um": params.h1 > 10e-6,
        "h2 > 10 um": params.h2 > 10e-6,
        "CO2 >= 0": min_CO2 >= 0.0,
        "CO >= 0": min_CO >= 0.0,
        "Cl2 >= 0": min_Cl2 >= 0.0,
        "Cl2 eff >= 0.95": float(split["Cl2_eff"]) >= 0.95,
        "CO eff >= 0.95": float(split["CO_eff"]) >= 0.95,
    }

    feasible = bool(all(constraints.values()))

    return {
        "params": params,
        "grid": grid,
        "C_Cl2": C_Cl2,
        "C_CO": C_CO,
        "C_CO2": C_CO2,
        "split": split,
        "Re": Re,
        "prod_theory": theory_prod,
        "prod_Cl2_out": Cl2_flow,
        "prod_CO_out": CO_flow,
        "CO2_consumed": CO2_consumed,
        "min_CO2": min_CO2,
        "constraints": constraints,
        "feasible": feasible,
    }


def plot_fields(outpath: Path, sol: Dict[str, object]) -> None:
    grid: Grid = sol["grid"]
    C_Cl2 = sol["C_Cl2"]
    C_CO = sol["C_CO"]
    C_CO2 = sol["C_CO2"]

    x_mm = grid.X * 1e3
    y_mm = grid.Y * 1e3

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)

    for ax, C, title, cmap in [
        (axes[0], C_Cl2, "Cl$_2$ [mol/m$^3$]", "Reds"),
        (axes[1], C_CO, "CO [mol/m$^3$]", "Blues"),
        (axes[2], C_CO2, "CO$_2$ [mol/m$^3$]", "Greens"),
    ]:
        im = ax.contourf(x_mm, y_mm, C, levels=40, cmap=cmap)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title(title)
        plt.colorbar(im, ax=ax)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=300)
    plt.close(fig)


def main() -> None:
    print("=" * 60)
    print("BEST-COMPATIBLE REACTOR STUDY (split-optimized, spec-compliant)")
    print("=" * 60)

    phys = PhysicalParams()

    ROOT = Path(".").resolve()
    FIG = ROOT / "figures"
    RES = ROOT / "results"
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    # --- base case (your current one) ---
    base = {"L": 0.018, "H": 9.5e-4, "v_areal": 1.5e-6, "j": 32.0}
    base_sol = solve_design(**base, Nx=81, Ny=81, phys=phys)
    plot_fields(FIG / "fields_base.png", base_sol)

    p: ReactorParams = base_sol["params"]
    sp = base_sol["split"]

    print("\nBASE CASE:")
    print(f"L={p.L*1e3:.2f} mm, H={p.H*1e3:.3f} mm, v={p.v_areal:.3e} m^2/s, j={p.j:.2f} A/m^2")
    print(f"h1={p.h1*1e6:.1f} um, h2={p.h2*1e6:.1f} um")
    print(f"Re(prompt)={base_sol['Re']:.2f}")
    print(f"Eff: CO={sp['CO_eff']*100:.2f}%, Cl2={sp['Cl2_eff']*100:.2f}%")
    print(f"Production theory: {base_sol['prod_theory']*1e6:.4f} x10^-6 mol/(m*s)")
    print(f"Production out:    CO={base_sol['prod_CO_out']*1e6:.4f}, Cl2={base_sol['prod_Cl2_out']*1e6:.4f} x10^-6")
    print(f"CO2 consumed(out): {base_sol['CO2_consumed']*1e6:.4f} x10^-6")
    print(f"min(CO2) = {base_sol['min_CO2']:.6f} mol/m^3")

    # --- sweeps around base ---
    sweeps = {
        "L": np.linspace(0.005, 0.08, 9),
        "H": np.linspace(2.0e-4, 9.9e-4, 9),
        "v_areal": np.geomspace(3e-7, 8e-6, 9),
        "j": np.linspace(5.0, 120.0, 9),
    }

    sweep_rows = []
    for name, values in sweeps.items():
        for val in values:
            d = dict(base)
            d[name] = float(val)
            sol = solve_design(**d, Nx=61, Ny=61, phys=phys)
            pp: ReactorParams = sol["params"]
            sp2 = sol["split"]
            sweep_rows.append(
                {
                    "sweep": name,
                    name: float(val),
                    "L": pp.L,
                    "H": pp.H,
                    "v_areal": pp.v_areal,
                    "j": pp.j,
                    "h1": pp.h1,
                    "h2": pp.h2,
                    "Re": sol["Re"],
                    "CO_eff": sp2["CO_eff"],
                    "Cl2_eff": sp2["Cl2_eff"],
                    "prod_theory": sol["prod_theory"],
                    "min_CO2": sol["min_CO2"],
                    "feasible": sol["feasible"],
                }
            )

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(RES / "sweeps.csv", index=False)

    # --- constrained random search for a better feasible design ---
    rng = np.random.default_rng(7)

    def vmax_from_Re(L: float, H: float) -> float:
        return 1000.0 * H * phys.mu / (phys.rho * L)

    best = base_sol if base_sol["feasible"] else None
    rs_rows = []

    L_min = 5e-3
    for _ in range(600):
        L = float(10 ** rng.uniform(np.log10(L_min), np.log10(1.0)))
        H = float(rng.uniform(2.0e-4, 9.9e-4))

        v_max = vmax_from_Re(L, H)
        v_areal = float(rng.uniform(0.2 * v_max, 0.95 * v_max))

        # keep j moderate; negative CO2 will mark infeasible
        j_cap_from_CO2 = float(0.9 * (phys.n * phys.F) * v_areal * phys.C_CO2_in / L)
        j_cap = float(min(200.0, 0.25 * j_cap_from_CO2))
        j = float(rng.uniform(5.0, max(5.0, j_cap)))

        sol = solve_design(L=L, H=H, v_areal=v_areal, j=j, Nx=51, Ny=51, phys=phys)
        rs_rows.append(
            {
                "L": L,
                "H": H,
                "v_areal": v_areal,
                "j": j,
                "h1": sol["params"].h1,
                "h2": sol["params"].h2,
                "Re": sol["Re"],
                "prod_theory": sol["prod_theory"],
                "CO_eff": sol["split"]["CO_eff"],
                "Cl2_eff": sol["split"]["Cl2_eff"],
                "min_CO2": sol["min_CO2"],
                "feasible": sol["feasible"],
            }
        )

        if sol["feasible"] and (best is None or sol["prod_theory"] > best["prod_theory"]):
            best = sol

    pd.DataFrame(rs_rows).to_csv(RES / "random_search.csv", index=False)

    if best is None:
        raise RuntimeError("No feasible design found; increase samples or relax ranges.")

    best_p: ReactorParams = best["params"]
    best2 = solve_design(L=best_p.L, H=best_p.H, v_areal=best_p.v_areal, j=best_p.j, Nx=101, Ny=101, phys=phys)
    plot_fields(FIG / "fields_optimal.png", best2)

    opt_p: ReactorParams = best2["params"]
    opt_sp = best2["split"]

    print("\nOPTIMAL (from constrained search):")
    print(f"L={opt_p.L*1e3:.2f} mm, H={opt_p.H*1e3:.3f} mm, v={opt_p.v_areal:.3e} m^2/s, j={opt_p.j:.2f} A/m^2")
    print(f"h1={opt_p.h1*1e6:.1f} um, h2={opt_p.h2*1e6:.1f} um")
    print(f"Re(prompt)={best2['Re']:.2f}")
    print(f"Eff: CO={opt_sp['CO_eff']*100:.2f}%, Cl2={opt_sp['Cl2_eff']*100:.2f}%")
    print(f"Production theory: {best2['prod_theory']*1e6:.4f} x10^-6 mol/(m*s)")
    print(f"min(CO2) = {best2['min_CO2']:.6f} mol/m^3")

    summary = {
        "base": {
            **base,
            "h1": float(p.h1),
            "h2": float(p.h2),
            "Re": float(base_sol["Re"]),
            "CO_eff": float(sp["CO_eff"]),
            "Cl2_eff": float(sp["Cl2_eff"]),
            "prod_theory": float(base_sol["prod_theory"]),
            "min_CO2": float(base_sol["min_CO2"]),
        },
        "optimal": {
            **asdict(opt_p),
            "Re": float(best2["Re"]),
            "CO_eff": float(opt_sp["CO_eff"]),
            "Cl2_eff": float(opt_sp["Cl2_eff"]),
            "prod_theory": float(best2["prod_theory"]),
            "min_CO2": float(best2["min_CO2"]),
        },
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
