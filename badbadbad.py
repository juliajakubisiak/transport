#!/usr/bin/env python3
# -*- coding: utf-8 -*-

def _solve_species_implicit(self, Vx, D, C_in, flux_top=0, flux_bottom=0):
    """Solve 2D transport equation using implicit method"""
    Ny, Nx = Vx.shape
    dx = self.L / (Nx - 1)
    dy = self.H / (Ny - 1)
    
    # DEBUG: Print BC info
    print(f"\nDEBUG BCs for species:")
    print(f"  flux_top = {flux_top:.3e} mol/m²·s")
    print(f"  flux_bottom = {flux_bottom:.3e} mol/m²·s")
    print(f"  D = {D:.3e} m²/s")
    print(f"  dy = {dy:.3e} m")
    print(f"  Expected C gradient at bottom: {flux_bottom/D:.3e} mol/m⁴")
    
    # Initialize concentration field
    C = np.ones((Ny, Nx)) * C_in
    
    # Time-stepping approach to steady state (pseudo-time)
    dt = min(0.1 * dx**2 / D, 0.1 * dy**2 / D, 0.1 * dx / self.v_max)
    tolerance = 1e-6
    max_iter = 50000
    
    print(f"  Solving: D={D:.1e}, flux_top={flux_top:.2e}, flux_bottom={flux_bottom:.2e}")
    
    for iter in range(max_iter):
        C_old = C.copy()
        
        # Update interior points using implicit scheme in y, explicit in x
        for i in range(1, Nx-1):  # Interior x-points
            # Build tridiagonal matrix for implicit solve in y-direction
            main_diag = np.ones(Ny)
            lower_diag = np.zeros(Ny-1)
            upper_diag = np.zeros(Ny-1)
            rhs = np.zeros(Ny)
            
            # ========== DEBUG: Print what's happening at boundaries ==========
            if iter == 0 and i == 1:
                print(f"\nDEBUG: Setting up BCs at column i={i}")
                print(f"  flux_top = {flux_top:.3e}, flux_bottom = {flux_bottom:.3e}")
            
            # Boundary conditions
            # Top wall (y = H): flux condition
            if flux_top != 0:
                # Production/consumption at wall
                main_diag[-1] = 1
                upper_diag[-2] = 0
                # Neumann BC: ∂C/∂y = -flux/D
                # Using finite difference: (C[-1] - C[-2])/dy = -flux/D
                # So C[-1] = C[-2] - flux * dy / D
                rhs[-1] = flux_top * dy / D
                if iter == 0 and i == 1:
                    print(f"  Top BC: C[{Ny-1}] = C[{Ny-2}] + {flux_top*dy/D:.3e}")
            else:
                # No flux: ∂C/∂y = 0
                main_diag[-1] = 1
                upper_diag[-2] = -1
                rhs[-1] = 0
                if iter == 0 and i == 1:
                    print(f"  Top BC: No flux (C[{Ny-1}] = C[{Ny-2}])")
            
            # Bottom wall (y = 0): flux condition
            if flux_bottom != 0:
                main_diag[0] = 1
                lower_diag[0] = 0
                # Neumann BC: ∂C/∂y = flux/D
                # Using finite difference: (C[1] - C[0])/dy = flux/D
                # So C[0] = C[1] - flux * dy / D
                rhs[0] = -flux_bottom * dy / D
                if iter == 0 and i == 1:
                    print(f"  Bottom BC: C[0] = C[1] - {flux_bottom*dy/D:.3e}")
            else:
                # No flux: ∂C/∂y = 0
                main_diag[0] = 1
                lower_diag[0] = -1
                rhs[0] = 0
                if iter == 0 and i == 1:
                    print(f"  Bottom BC: No flux (C[0] = C[1])")
            
            # Interior points
            for j in range(1, Ny-1):
                # Diffusion coefficients
                alpha = D * dt / dy**2
                beta = D * dt / dx**2
                
                # Convection in x-direction (upwind scheme)
                if Vx[j, i] > 0:
                    conv = Vx[j, i] * dt / dx * (C_old[j, i-1] - C_old[j, i])
                else:
                    conv = Vx[j, i] * dt / dx * (C_old[j, i] - C_old[j, i+1])
                
                # Crank-Nicolson like update
                main_diag[j] = 1 + alpha
                lower_diag[j-1] = -alpha/2
                upper_diag[j] = -alpha/2
                rhs[j] = C_old[j, i] + alpha/2 * (C_old[j-1, i] - 2*C_old[j, i] + C_old[j+1, i]) + conv
            
            # Solve tridiagonal system
            # Simple Thomas algorithm for tridiagonal
            a = np.zeros(Ny)
            b = main_diag.copy()
            c = upper_diag.copy()
            d = rhs.copy()
            
            # Forward elimination
            for j in range(1, Ny):
                w = lower_diag[j-1] / b[j-1]
                b[j] = b[j] - w * c[j-1]
                d[j] = d[j] - w * d[j-1]
            
            # Back substitution
            C_col = np.zeros(Ny)
            C_col[-1] = d[-1] / b[-1]
            for j in range(Ny-2, -1, -1):
                C_col[j] = (d[j] - c[j] * C_col[j+1]) / b[j]
            
            # ========== DEBUG: Check if solution makes sense ==========
            if iter == 0 and i == 1:
                print(f"\nDEBUG: First column solution (i={i}):")
                print(f"  C[0] (bottom) = {C_col[0]:.3e}")
                print(f"  C[1] = {C_col[1]:.3e}")
                print(f"  C[{Ny-2}] = {C_col[Ny-2]:.3e}")
                print(f"  C[{Ny-1}] (top) = {C_col[Ny-1]:.3e}")
                if flux_bottom != 0:
                    actual_flux = D * (C_col[1] - C_col[0]) / dy
                    print(f"  Actual bottom flux = {actual_flux:.3e} (target: {flux_bottom:.3e})")
            
            C[:, i] = C_col
        
        # Boundary conditions
        C[:, 0] = C_in  # Inlet
        C[:, -1] = C[:, -2]  # Outlet: zero gradient
        
        # Ensure non-negative concentrations
        C = np.maximum(C, 0)
        
        # Check convergence
        residual = np.max(np.abs(C - C_old))
        if residual < tolerance:
            print(f"    Converged in {iter+1} iterations, residual: {residual:.2e}")
            
            # DEBUG: Check final fluxes at walls
            print(f"\nDEBUG Final wall fluxes (middle of reactor):")
            mid_x = Nx // 2
            flux_bottom_actual = -D * (C[1, mid_x] - C[0, mid_x]) / dy
            flux_top_actual = -D * (C[-1, mid_x] - C[-2, mid_x]) / dy
            print(f"  Bottom actual flux: {flux_bottom_actual:.3e} (target: {flux_bottom:.3e})")
            print(f"  Top actual flux: {flux_top_actual:.3e} (target: {flux_top:.3e})")
            
            break
    
    return C