from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class PhysicalParams:
    # Diffusion coefficients in water (m^2/s)
    D_Cl2: float = 1.2e-9  # 1.2e-5 cm^2/s
    D_CO: float = 2.0e-9   # 2.0e-5 cm^2/s
    D_CO2: float = 2.0e-9  # 2.0e-5 cm^2/s

    F: float = 96485.0
    n: int = 2

    rho: float = 1000.0  # kg/m^3
    mu: float = 1.0e-3   # Pa*s

    # Inlet concentrations (mol/m^3)
    C_CO2_in: float = 30.0
    C_CO_in: float = 0.0
    C_Cl2_in: float = 0.0


@dataclass(frozen=True)
class ReactorParams:
    L: float        # m
    H: float        # m
    v_areal: float  # m^2/s (areal flowrate; per unit depth into page)
    j: float        # A/m^2
    h1: float       # m (top outlet branch height; Cl2 collection)

    @property
    def h2(self) -> float:
        return self.H - self.h1


@dataclass(frozen=True)
class Grid:
    x: np.ndarray  # (Nx,)
    y: np.ndarray  # (Ny,)
    X: np.ndarray  # (Ny, Nx)
    Y: np.ndarray  # (Ny, Nx)
    dx: float
    dy: float


def make_grid(L: float, H: float, Nx: int, Ny: int) -> Grid:
    x = np.linspace(0.0, L, Nx)
    y = np.linspace(-H / 2.0, H / 2.0, Ny)
    X, Y = np.meshgrid(x, y)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    return Grid(x=x, y=y, X=X, Y=Y, dx=dx, dy=dy)


def velocity_profile(v_areal: float, H: float, y: np.ndarray) -> np.ndarray:
    """Parabolic profile with y=0 at center.

    Given areal flowrate v = ∫_{-H/2}^{H/2} v_x(y) dy,
    v_x(y) = v_max(1 - (2y/H)^2), and v = (2/3) v_max H.
    """
    v_max = 3.0 * v_areal / (2.0 * H)
    return v_max * (1.0 - (2.0 * y / H) ** 2)


def faradaic_flux(j: float, phys: PhysicalParams) -> float:
    """Molar flux (mol/m^2/s) corresponding to current density j."""
    return j / (phys.n * phys.F)


def reynolds_number(params: ReactorParams, phys: PhysicalParams) -> float:
    # Problem statement: Re = rho * v * L / (H * mu), using areal flowrate v (m^2/s)
    return phys.rho * params.v_areal * params.L / (params.H * phys.mu)


def _idx(i: int, j: int, Ny: int) -> int:
    return i * Ny + j


def solve_species_steady(
    params: ReactorParams,
    phys: PhysicalParams,
    grid: Grid,
    D: float,
    C_in: float,
    flux_top: float,
    flux_bottom: float,
    debug: bool = False,
) -> np.ndarray:
    """Solve the steady advection–diffusion equation:

        D(∂²C/∂x² + ∂²C/∂y²) - v_x(y) ∂C/∂x = 0.

    Boundary conditions (using **inward** normal into the fluid):
    - Inlet (x=0): C = C_in
    - Outlet (x=L): ∂C/∂x = 0
    - Bottom wall (y=-H/2): -D ∂C/∂y = flux_bottom (positive = generation into fluid)
    - Top wall (y=+H/2): +D ∂C/∂y = flux_top (positive = generation into fluid)

    Discretization:
    - Diffusion: central differences
    - Convection in x: first-order upwind (v_x >= 0 everywhere here)
    - Neumann flux walls: enforced via ghost-node elimination so boundary nodes
      still satisfy the PDE in x (prevents an underdetermined system).
    """
    Nx = grid.x.size
    Ny_full = grid.y.size
    if Ny_full < 3:
        raise ValueError("Ny must be >= 3 to support wall flux BCs.")

    # Solve only for interior y-nodes (exclude the two walls); eliminate wall nodes
    # using first-order Neumann relations. This avoids ill-posed/over-stiff boundary rows.
    Ny_int = Ny_full - 2  # j = 1..Ny_full-2

    vx = velocity_profile(params.v_areal, params.H, grid.y)  # (Ny_full,)

    def idx_int(i: int, j_int: int) -> int:
        return i * Ny_int + j_int

    A = lil_matrix((Nx * Ny_int, Nx * Ny_int), dtype=float)
    b = np.zeros(Nx * Ny_int, dtype=float)

    dx = grid.dx
    dy = grid.dy

    for i in range(Nx):
        for j_int in range(Ny_int):
            j = j_int + 1  # map to full-y index
            p = idx_int(i, j_int)

            # Inlet: Dirichlet for all interior y nodes
            if i == 0:
                A[p, p] = 1.0
                b[p] = C_in
                continue

            # Outlet: zero x-gradient on interior y nodes
            if i == Nx - 1:
                A[p, p] = 1.0
                A[p, idx_int(i - 1, j_int)] = -1.0
                b[p] = 0.0
                continue

            vj = vx[j]

            # X-direction discretization (upwind for positive vj):
            # D*C_xx - vj*C_x = 0, with C_x ≈ (C_i - C_{i-1})/dx
            Apxp = D / dx**2
            Apxm = (D / dx**2) + (vj / dx)
            Ap_x = (-2.0 * D / dx**2) - (vj / dx)

            # Y-direction discretization with wall-elimination at j=1 and j=Ny_full-2
            rhs = 0.0

            if j_int == 0:
                # Adjacent to bottom wall. Use C_wall = C_1 + (flux_bottom * dy / D)
                # y-Laplacian contribution at j=1:
                # D*(C2 - 2C1 + C0)/dy^2 with C0=C1+flux*dy/D
                # => D*(C2 - C1)/dy^2 + flux_bottom/dy
                Ap_y = -D / dy**2
                Apyp = D / dy**2  # to j=2 (j_int+1)
                rhs = -flux_bottom / dy

                A[p, p] = Ap_x + Ap_y
                A[p, idx_int(i + 1, j_int)] = Apxp
                A[p, idx_int(i - 1, j_int)] = Apxm
                A[p, idx_int(i, j_int + 1)] = Apyp
                b[p] = rhs
                continue

            if j_int == Ny_int - 1:
                # Adjacent to top wall. Use C_wall = C_{Ny-2} + (flux_top * dy / D)
                # y-Laplacian at j=Ny-2:
                # D*(C_top - 2C_{Ny-2} + C_{Ny-3})/dy^2 with C_top=C_{Ny-2}+flux*dy/D
                # => D*(C_{Ny-3} - C_{Ny-2})/dy^2 + flux_top/dy
                Ap_y = -D / dy**2
                Apym = D / dy**2  # to j=Ny-3 (j_int-1)
                rhs = -flux_top / dy

                A[p, p] = Ap_x + Ap_y
                A[p, idx_int(i + 1, j_int)] = Apxp
                A[p, idx_int(i - 1, j_int)] = Apxm
                A[p, idx_int(i, j_int - 1)] = Apym
                b[p] = rhs
                continue

            # Interior in y
            Ap_y = -2.0 * D / dy**2
            Apyp = D / dy**2
            Apym = D / dy**2

            A[p, p] = Ap_x + Ap_y
            A[p, idx_int(i + 1, j_int)] = Apxp
            A[p, idx_int(i - 1, j_int)] = Apxm
            A[p, idx_int(i, j_int + 1)] = Apyp
            A[p, idx_int(i, j_int - 1)] = Apym
            b[p] = 0.0

    A_csr = A.tocsr()
    C_int_vec = spsolve(A_csr, b)
    if debug:
        r = A_csr @ C_int_vec - b
        print("residual_inf", float(np.max(np.abs(r))), "residual_l2", float(np.linalg.norm(r)))

    C_int = C_int_vec.reshape((Nx, Ny_int)).T  # (Ny_int, Nx)

    # Reconstruct full field including wall nodes from Neumann relations
    C = np.zeros((Ny_full, Nx), dtype=float)
    C[1:-1, :] = C_int

    # Bottom wall: C0 = C1 + flux_bottom*dy/D
    C[0, :] = C[1, :] + (flux_bottom * dy / D)
    # Top wall: C_top = C_{Ny-2} + flux_top*dy/D
    C[-1, :] = C[-2, :] + (flux_top * dy / D)

    # Enforce inlet exactly for all y nodes
    C[:, 0] = C_in
    return C


def outlet_molar_flow_per_depth(grid: Grid, params: ReactorParams, C: np.ndarray) -> float:
    """Molar flow rate per unit depth through outlet plane (mol/(m*s))."""
    vx = velocity_profile(params.v_areal, params.H, grid.y)
    return float(np.trapezoid(vx * C[:, -1], grid.y))


def outlet_molar_flow_split(grid: Grid, params: ReactorParams, C: np.ndarray) -> Tuple[float, float]:
    """Return (top_branch, bottom_branch) molar flow per unit depth at outlet."""
    vx = velocity_profile(params.v_areal, params.H, grid.y)

    y_top_start = params.H / 2.0 - params.h1
    y_bottom_end = -params.H / 2.0 + params.h2

    top_mask = grid.y >= y_top_start
    bottom_mask = grid.y <= y_bottom_end

    top = float(np.trapezoid(vx[top_mask] * C[top_mask, -1], grid.y[top_mask]))
    bottom = float(np.trapezoid(vx[bottom_mask] * C[bottom_mask, -1], grid.y[bottom_mask]))
    return top, bottom


def performance_metrics(
    params: ReactorParams,
    phys: PhysicalParams,
    Nx: int = 61,
    Ny: int = 61,
) -> Dict[str, float | bool | Dict[str, bool]]:
    grid = make_grid(params.L, params.H, Nx=Nx, Ny=Ny)
    N = faradaic_flux(params.j, phys)

    # Species PDE solves (independent linear problems)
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

    # Outlet split flows
    Cl2_top, Cl2_bottom = outlet_molar_flow_split(grid, params, C_Cl2)
    CO_top, CO_bottom = outlet_molar_flow_split(grid, params, C_CO)

    Cl2_total = Cl2_top + Cl2_bottom
    CO_total = CO_top + CO_bottom

    Cl2_eff = (Cl2_top / Cl2_total) if Cl2_total > 0 else 0.0
    CO_eff = (CO_bottom / CO_total) if CO_total > 0 else 0.0

    # Faradaic production rates per unit depth (mol/(m*s))
    prod_Cl2 = N * params.L
    prod_CO = N * params.L

    # Constraints
    Re = reynolds_number(params, phys)
    min_Cl2 = float(np.min(C_Cl2))
    min_CO = float(np.min(C_CO))
    min_CO2 = float(np.min(C_CO2))

    constraints = {
        "L < 1 m": params.L < 1.0,
        "H < 1 mm": params.H < 1.0e-3,
        "Re < 1000": Re < 1000.0,
        "h1 > 10 um": params.h1 > 10e-6,
        "h2 > 10 um": params.h2 > 10e-6,
        "CO2 >= 0": min_CO2 >= -1e-12,
        "CO >= 0": min_CO >= -1e-12,
        "Cl2 >= 0": min_Cl2 >= -1e-12,
        "Cl2 eff >= 0.95": Cl2_eff >= 0.95,
        "CO eff >= 0.95": CO_eff >= 0.95,
    }

    feasible = bool(all(constraints.values()))

    return {
        "feasible": feasible,
        "constraints": constraints,
        "grid_Nx": Nx,
        "grid_Ny": Ny,
        "Re": float(Re),
        "N_flux": float(N),
        "prod_CO": float(prod_CO),
        "prod_Cl2": float(prod_Cl2),
        "Cl2_eff": float(Cl2_eff),
        "CO_eff": float(CO_eff),
        "min_CO2": float(min_CO2),
        "min_CO": float(min_CO),
        "min_Cl2": float(min_Cl2),
        # Return fields too (used for plotting)
        "_x": grid.x,
        "_y": grid.y,
        "_C_Cl2": C_Cl2,
        "_C_CO": C_CO,
        "_C_CO2": C_CO2,
    }
