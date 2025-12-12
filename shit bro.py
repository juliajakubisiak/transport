#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# DEBUGGABLE IMPLICIT SOLVER
# ============================================================================

class DebugImplicitSolver:
    def __init__(self):
        # Constants
        self.D_Cl2 = 1.2e-9      # m²/s
        self.D_CO = 2.0e-9       # m²/s  
        self.D_CO2 = 2.0e-9      # m²/s
        self.F = 96485           # C/mol
        self.n = 2               # electrons per reaction
        
        # Physical properties
        self.rho = 1000          # kg/m³
        self.mu = 0.001          # Pa·s
        
        # Parameters
        self.L = 0.1             # m
        self.H = 0.0005          # m (500 µm)
        self.j = 50.0            # A/m²
        self.v_areal = 2.0e-6    # m²/s
        
        # Derived
        self.v_avg = self.v_areal / self.H
        self.v_max = 1.5 * self.v_avg
        
        # Inlet concentrations (mol/m³)
        self.C_CO2_in = 30.0
        self.C_Cl2_in = 0.0
        self.C_CO_in = 0.0
        
        # Molar flux from Faraday's law
        self.N_star = self.j / (self.n * self.F)
        
        print("="*60)
        print("DEBUGGABLE IMPLICIT SOLVER")
        print("="*60)
        print(f"N_star = {self.N_star:.3e} mol/m²·s")
        print("="*60)
    
    def solve_all_species_debug(self):
        """Solve with debug output"""
        # Grid
        Nx, Ny = 21, 21  # Coarse for debugging
        dx = self.L / (Nx - 1)
        dy = self.H / (Ny - 1)
        
        # Coordinates
        x = np.linspace(0, self.L, Nx)
        y = np.linspace(0, self.H, Ny)
        X, Y = np.meshgrid(x, y)
        
        # Velocity profile
        y_norm = y - self.H/2
        Vx_profile = self.v_max * (1 - (2*y_norm/self.H)**2)
        Vx = np.tile(Vx_profile, (Nx, 1)).T
        
        print(f"\nGrid: Nx={Nx}, Ny={Ny}, dx={dx:.3e}, dy={dy:.3e}")
        print(f"v_max = {self.v_max:.3e} m/s")
        
        # Solve each with debug
        print("\n" + "="*60)
        print("SOLVING Cl₂ (production at top)")
        print("="*60)
        C_Cl2 = self._solve_species_debug(Vx, self.D_Cl2, self.C_Cl2_in, 
                                         flux_top=self.N_star, flux_bottom=0,
                                         species_name="Cl₂")
        
        print("\n" + "="*60)
        print("SOLVING CO (production at bottom)")
        print("="*60)
        C_CO = self._solve_species_debug(Vx, self.D_CO, self.C_CO_in,
                                        flux_top=0, flux_bottom=self.N_star,
                                        species_name="CO")
        
        print("\n" + "="*60)
        print("SOLVING CO₂ (consumption at bottom)")
        print("="*60)
        C_CO2 = self._solve_species_debug(Vx, self.D_CO2, self.C_CO2_in,
                                         flux_top=0, flux_bottom=-self.N_star,
                                         species_name="CO₂")
        
        return X, Y, Vx, C_Cl2, C_CO, C_CO2
    
    def _solve_species_debug(self, Vx, D, C_in, flux_top=0, flux_bottom=0, species_name="Species"):
        """Solve with detailed debug output"""
        Ny, Nx = Vx.shape
        dx = self.L / (Nx - 1)
        dy = self.H / (Ny - 1)
        
        print(f"\n{species_name} setup:")
        print(f"  D = {D:.3e} m²/s")
        print(f"  C_in = {C_in:.3e} mol/m³")
        print(f"  flux_top = {flux_top:.3e} mol/m²·s")
        print(f"  flux_bottom = {flux_bottom:.3e} mol/m²·s")
        print(f"  Expected gradient at wall: {abs(flux_bottom)/D:.3e} mol/m⁴")
        
        # Initialize
        C = np.ones((Ny, Nx)) * C_in
        C_old = C.copy()
        
        dt = 0.1 * min(dx**2 / D, dy**2 / D, dx / self.v_max)
        print(f"  dt = {dt:.3e} s")
        
        max_iter = 1000
        tolerance = 1e-6
        
        print("\nStarting iterations...")
        
        for iter in range(max_iter):
            C_old = C.copy()
            
            # Solve column by column
            for i in range(1, Nx-1):
                # Setup matrix for this column
                main_diag = np.ones(Ny)
                lower_diag = np.zeros(Ny-1)
                upper_diag = np.zeros(Ny-1)
                rhs = np.zeros(Ny)
                
                # BOTTOM WALL (y=0)
                if flux_bottom != 0:
                    # Neumann BC: dC/dy = flux_bottom / D
                    # Finite difference: (C[1] - C[0])/dy = flux_bottom/D
                    # So: C[0] = C[1] - flux_bottom*dy/D
                    main_diag[0] = 1.0
                    lower_diag[0] = 0.0  # Not used for j=0
                    rhs[0] = -flux_bottom * dy / D
                    
                    if iter == 0 and i == 1:
                        print(f"\n  DEBUG Bottom BC setup:")
                        print(f"    Equation: C[0] = C[1] - ({flux_bottom:.3e} * {dy:.3e} / {D:.3e})")
                        print(f"    rhs[0] = {rhs[0]:.3e}")
                else:
                    # No flux: dC/dy = 0
                    main_diag[0] = 1.0
                    lower_diag[0] = -1.0
                    rhs[0] = 0.0
                
                # TOP WALL (y=H)
                if flux_top != 0:
                    # Neumann BC: dC/dy = -flux_top / D  (negative because outward normal is -y at top)
                    # Finite difference: (C[-1] - C[-2])/dy = -flux_top/D
                    # So: C[-1] = C[-2] - flux_top*dy/D
                    main_diag[-1] = 1.0
                    upper_diag[-2] = 0.0
                    rhs[-1] = flux_top * dy / D
                    
                    if iter == 0 and i == 1:
                        print(f"\n  DEBUG Top BC setup:")
                        print(f"    Equation: C[{Ny-1}] = C[{Ny-2}] + ({flux_top:.3e} * {dy:.3e} / {D:.3e})")
                        print(f"    rhs[{Ny-1}] = {rhs[-1]:.3e}")
                else:
                    # No flux
                    main_diag[-1] = 1.0
                    upper_diag[-2] = -1.0
                    rhs[-1] = 0.0
                
                # INTERIOR POINTS (j=1 to Ny-2)
                for j in range(1, Ny-1):
                    alpha = D * dt / dy**2
                    
                    # Convection (upwind)
                    if Vx[j, i] > 0:
                        conv = Vx[j, i] * dt / dx * (C_old[j, i-1] - C_old[j, i])
                    else:
                        conv = Vx[j, i] * dt / dx * (C_old[j, i] - C_old[j, i+1])
                    
                    # Implicit diffusion in y
                    main_diag[j] = 1.0 + alpha
                    lower_diag[j-1] = -alpha/2
                    upper_diag[j] = -alpha/2
                    rhs[j] = C_old[j, i] + alpha/2 * (C_old[j-1, i] - 2*C_old[j, i] + C_old[j+1, i]) + conv
                
                # Solve tridiagonal
                # Thomas algorithm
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
                
                # Check for NaNs
                if np.any(np.isnan(C_col)):
                    print(f"  WARNING: NaNs in column {i} at iteration {iter}")
                    C_col = np.nan_to_num(C_col, nan=0.0)
                
                C[:, i] = C_col
                
                # DEBUG: First iteration, first interior column
                if iter == 0 and i == 1:
                    print(f"\n  DEBUG First column solution:")
                    print(f"    C[0] (bottom) = {C_col[0]:.6e}")
                    print(f"    C[1] = {C_col[1]:.6e}")
                    print(f"    C[{Ny-2}] = {C_col[Ny-2]:.6e}")
                    print(f"    C[{Ny-1}] (top) = {C_col[Ny-1]:.6e}")
                    
                    # Check actual flux
                    if flux_bottom != 0:
                        actual_flux_bottom = -D * (C_col[1] - C_col[0]) / dy
                        print(f"    Actual bottom flux = {actual_flux_bottom:.3e} (target: {flux_bottom:.3e})")
                        print(f"    Error = {(actual_flux_bottom - flux_bottom)/flux_bottom*100:.1f}%")
                    
                    if flux_top != 0:
                        actual_flux_top = -D * (C_col[-1] - C_col[-2]) / dy
                        print(f"    Actual top flux = {actual_flux_top:.3e} (target: {flux_top:.3e})")
                        print(f"    Error = {(actual_flux_top - flux_top)/flux_top*100:.1f}%")
            
            # Boundary conditions
            C[:, 0] = C_in  # Inlet
            C[:, -1] = C[:, -2]  # Outlet (zero gradient)
            
            # Non-negative
            C = np.maximum(C, 0)
            
            # Check convergence
            residual = np.max(np.abs(C - C_old))
            
            if iter % 100 == 0:
                print(f"  Iter {iter}: residual = {residual:.3e}")
            
            if residual < tolerance:
                print(f"\n  {species_name} converged in {iter+1} iterations")
                
                # Final flux check
                mid_x = Nx // 2
                flux_bottom_final = -D * (C[1, mid_x] - C[0, mid_x]) / dy
                flux_top_final = -D * (C[-1, mid_x] - C[-2, mid_x]) / dy
                
                print(f"  Final fluxes at reactor middle:")
                print(f"    Bottom: {flux_bottom_final:.3e} (target: {flux_bottom:.3e})")
                print(f"    Top: {flux_top_final:.3e} (target: {flux_top:.3e})")
                
                # Check if fluxes are applied in right direction
                if flux_bottom > 0 and flux_bottom_final < 0:
                    print(f"  WARNING: Bottom flux has wrong sign!")
                if flux_top > 0 and flux_top_final < 0:
                    print(f"  WARNING: Top flux has wrong sign!")
                
                break
            
            if iter == max_iter - 1:
                print(f"  WARNING: {species_name} did not converge in {max_iter} iterations")
                print(f"  Final residual = {residual:.3e}")
        
        return C
    
    def analyze_results(self, X, Y, C_Cl2, C_CO, C_CO2):
        """Quick analysis"""
        Ny, Nx = X.shape
        
        print("\n" + "="*60)
        print("ANALYSIS")
        print("="*60)
        
        # Check concentrations
        print(f"\nOutlet concentrations (last column):")
        print(f"Cl₂: min={np.min(C_Cl2[:,-1]):.3e}, max={np.max(C_Cl2[:,-1]):.3e}, avg={np.mean(C_Cl2[:,-1]):.3e}")
        print(f"CO:  min={np.min(C_CO[:,-1]):.3e}, max={np.max(C_CO[:,-1]):.3e}, avg={np.mean(C_CO[:,-1]):.3e}")
        print(f"CO₂: min={np.min(C_CO2[:,-1]):.3e}, max={np.max(C_CO2[:,-1]):.3e}, avg={np.mean(C_CO2[:,-1]):.3e}")
        
        # Check if CO is actually being produced
        co_produced = np.mean(C_CO[:,-1]) - self.C_CO_in
        print(f"\nCO production (outlet avg - inlet): {co_produced:.3e} mol/m³")
        
        # Mass balance check
        CO2_consumed = self.v_areal * (self.C_CO2_in - np.mean(C_CO2[:,-1]))
        theoretical_CO_prod = self.j * self.L / (self.n * self.F)
        print(f"\nMass balance:")
        print(f"CO₂ consumed (from flow): {CO2_consumed:.3e} mol/(m·s)")
        print(f"Theoretical CO production: {theoretical_CO_prod:.3e} mol/(m·s)")
        print(f"Ratio: {CO2_consumed/theoretical_CO_prod:.3f}")
        
        # Simple efficiency
        dy = self.H / (Ny - 1)
        y = Y[:, 0]
        split_idx = int(Ny * 0.4)  # 40% for CO
        
        CO_bottom = np.mean(C_CO[:split_idx, -1])
        CO_total = np.mean(C_CO[:, -1])
        if CO_total > 0:
            CO_eff = CO_bottom / CO_total
            print(f"\nSimple CO efficiency (bottom 40% / total): {CO_eff*100:.1f}%")
        else:
            print(f"\nWARNING: No CO at outlet!")

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*60)
    print("DEBUG RUN - FINDING THE BUG")
    print("="*60)
    
    solver = DebugImplicitSolver()
    
    print("\nCalculating N_star from Faraday's law:")
    print(f"j = {solver.j} A/m²")
    print(f"n = {solver.n}")
    print(f"F = {solver.F} C/mol")
    print(f"N_star = j/(nF) = {solver.j}/({solver.n}*{solver.F}) = {solver.N_star:.6e} mol/m²·s")
    
    X, Y, Vx, C_Cl2, C_CO, C_CO2 = solver.solve_all_species_debug()
    
    solver.analyze_results(X, Y, C_Cl2, C_CO, C_CO2)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("Check if:")
    print("1. BC equations are set up correctly")
    print("2. Flux signs are correct (production = positive flux INTO fluid)")
    print("3. Matrix is being solved properly")
    print("4. CO actually has non-zero concentration at outlet")

if __name__ == "__main__":
    main()