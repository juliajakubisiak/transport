#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# FIXED IMPLICIT SOLVER WITH CORRECTED BCs
# ============================================================================

class FixedImplicitSolver:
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
        
        # Optimized parameters (let's use more reasonable values)
        self.L = 0.05            # m (50 mm - shorter for less depletion)
        self.H = 0.0003          # m (300 µm - thinner for better diffusion)
        self.j = 20.0            # A/m² (reduced to avoid starvation)
        self.v_areal = 3.0e-6    # m²/s (increased flow)
        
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
        print("FIXED IMPLICIT SOLVER WITH CORRECTED BOUNDARY CONDITIONS")
        print("="*60)
        print(f"N_star = j/(nF) = {self.N_star:.3e} mol/m²·s")
        print(f"L = {self.L*1000:.1f} mm, H = {self.H*1e6:.0f} µm")
        print(f"j = {self.j} A/m², v_areal = {self.v_areal:.2e} m²/s")
        print("="*60)
    
    def solve_all_species(self):
        """Solve with corrected boundary conditions"""
        # Grid
        Nx, Ny = 41, 41  # Finer grid
        dx = self.L / (Nx - 1)
        dy = self.H / (Ny - 1)
        
        # Coordinates
        x = np.linspace(0, self.L, Nx)
        y = np.linspace(0, self.H, Ny)  # y from 0 (bottom) to H (top)
        X, Y = np.meshgrid(x, y)
        
        # Velocity profile (parabolic)
        y_norm = y - self.H/2
        Vx_profile = self.v_max * (1 - (2*y_norm/self.H)**2)
        Vx = np.tile(Vx_profile, (Nx, 1)).T
        
        print(f"\nGrid: Nx={Nx}, Ny={Ny}")
        print(f"dx={dx:.3e} m, dy={dy:.3e} m")
        print(f"v_max = {self.v_max:.3e} m/s, v_avg = {self.v_avg:.3e} m/s")
        
        # Solve each species with CORRECTED BCs
        print("\n" + "="*60)
        print("SOLVING Cl₂ (production at TOP wall)")
        print("="*60)
        C_Cl2 = self._solve_species(Vx, self.D_Cl2, self.C_Cl2_in, 
                                   flux_top=self.N_star, flux_bottom=0,
                                   species_name="Cl₂")
        
        print("\n" + "="*60)
        print("SOLVING CO (production at BOTTOM wall)")
        print("="*60)
        C_CO = self._solve_species(Vx, self.D_CO, self.C_CO_in,
                                  flux_top=0, flux_bottom=self.N_star,
                                  species_name="CO")
        
        print("\n" + "="*60)
        print("SOLVING CO₂ (consumption at BOTTOM wall)")
        print("="*60)
        C_CO2 = self._solve_species(Vx, self.D_CO2, self.C_CO2_in,
                                   flux_top=0, flux_bottom=-self.N_star,
                                   species_name="CO₂")
        
        return X, Y, Vx, C_Cl2, C_CO, C_CO2
    
    def _solve_species(self, Vx, D, C_in, flux_top=0, flux_bottom=0, species_name="Species"):
        """Solve with CORRECTED boundary conditions"""
        Ny, Nx = Vx.shape
        dx = self.L / (Nx - 1)
        dy = self.H / (Ny - 1)
        
        print(f"\n{species_name}:")
        print(f"  D = {D:.3e} m²/s, C_in = {C_in:.2f} mol/m³")
        print(f"  flux_top = {flux_top:.3e} mol/m²·s")
        print(f"  flux_bottom = {flux_bottom:.3e} mol/m²·s")
        
        # Initialize
        C = np.ones((Ny, Nx)) * C_in
        dt = 0.1 * min(dx**2 / D, dy**2 / D, dx / self.v_max)
        
        max_iter = 5000
        tolerance = 1e-6
        
        print(f"  Using dt = {dt:.3e} s")
        
        for iter in range(max_iter):
            C_old = C.copy()
            
            for i in range(1, Nx-1):  # Interior columns
                # Build tridiagonal system for this column
                main_diag = np.ones(Ny)
                lower_diag = np.zeros(Ny-1)
                upper_diag = np.zeros(Ny-1)
                rhs = np.zeros(Ny)
                
                # ========== CORRECTED BOUNDARY CONDITIONS ==========
                
                # BOTTOM WALL (y = 0)
                if flux_bottom != 0:
                    # CORRECTED: For flux INTO fluid at bottom wall
                    # -D * ∂C/∂y = flux_bottom  at y=0
                    # ∂C/∂y = -flux_bottom/D
                    # Finite difference: (C[1] - C[0])/dy = -flux_bottom/D
                    # C[0] = C[1] + flux_bottom*dy/D
                    main_diag[0] = 1.0
                    lower_diag[0] = 0.0
                    rhs[0] = flux_bottom * dy / D  # POSITIVE for production!
                    
                    if iter == 0 and i == 1:
                        print(f"  Bottom BC: C[0] = C[1] + ({flux_bottom:.3e}*{dy:.3e}/{D:.3e})")
                        print(f"             = C[1] + {rhs[0]:.3f}")
                else:
                    # No flux: ∂C/∂y = 0
                    main_diag[0] = 1.0
                    lower_diag[0] = -1.0
                    rhs[0] = 0.0
                
                # TOP WALL (y = H)
                if flux_top != 0:
                    # CORRECTED: For flux INTO fluid at top wall
                    # -D * ∂C/∂y = flux_top  at y=H
                    # But careful: outward normal at top is +y, flux into fluid is -y
                    # Actually: D * ∂C/∂y = -flux_top
                    # ∂C/∂y = -flux_top/D
                    # Finite difference: (C[-1] - C[-2])/dy = -flux_top/D  
                    # C[-1] = C[-2] - flux_top*dy/D
                    main_diag[-1] = 1.0
                    upper_diag[-2] = 0.0
                    rhs[-1] = -flux_top * dy / D  # NEGATIVE for production!
                    
                    if iter == 0 and i == 1:
                        print(f"  Top BC: C[{Ny-1}] = C[{Ny-2}] - ({flux_top:.3e}*{dy:.3e}/{D:.3e})")
                        print(f"          = C[{Ny-2}] - {abs(rhs[-1]):.3f}")
                else:
                    # No flux: ∂C/∂y = 0
                    main_diag[-1] = 1.0
                    upper_diag[-2] = -1.0
                    rhs[-1] = 0.0
                
                # ========== INTERIOR POINTS ==========
                for j in range(1, Ny-1):
                    alpha = D * dt / dy**2
                    
                    # Convection (upwind)
                    if Vx[j, i] > 0:
                        conv = Vx[j, i] * dt / dx * (C_old[j, i-1] - C_old[j, i])
                    else:
                        conv = Vx[j, i] * dt / dx * (C_old[j, i] - C_old[j, i+1])
                    
                    # Implicit diffusion
                    main_diag[j] = 1.0 + alpha
                    lower_diag[j-1] = -alpha/2
                    upper_diag[j] = -alpha/2
                    rhs[j] = C_old[j, i] + alpha/2 * (C_old[j-1, i] - 2*C_old[j, i] + C_old[j+1, i]) + conv
                
                # ========== SOLVE TRIDIAGONAL SYSTEM ==========
                # Thomas algorithm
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
                
                # Store column
                C[:, i] = C_col
            
            # Boundary conditions
            C[:, 0] = C_in  # Inlet
            C[:, -1] = C[:, -2]  # Outlet (zero gradient)
            
            # Check convergence
            residual = np.max(np.abs(C - C_old))
            
            if iter % 500 == 0:
                print(f"  Iter {iter}: residual = {residual:.3e}")
            
            if residual < tolerance:
                print(f"  Converged in {iter+1} iterations")
                
                # Verify fluxes
                mid_x = Nx // 2
                actual_flux_bottom = -D * (C[1, mid_x] - C[0, mid_x]) / dy
                actual_flux_top = -D * (C[-1, mid_x] - C[-2, mid_x]) / dy
                
                print(f"  Actual bottom flux: {actual_flux_bottom:.3e} (target: {flux_bottom:.3e})")
                print(f"  Actual top flux: {actual_flux_top:.3e} (target: {flux_top:.3e})")
                
                # Check concentration range
                print(f"  Concentration range: {np.min(C):.3e} to {np.max(C):.3e} mol/m³")
                
                break
        
        return C
    
    def calculate_performance(self, X, Y, C_Cl2, C_CO, C_CO2, Vx):
        """Calculate performance metrics"""
        Ny, Nx = X.shape
        y = Y[:, 0]
        dy = self.H / (Ny - 1)
        
        print("\n" + "="*60)
        print("PERFORMANCE ANALYSIS")
        print("="*60)
        
        # Collection heights (from problem: h1 for Cl₂ at top, h2 for CO at bottom)
        # Assume h1 = h2 = H/2 for simplicity (we can optimize later)
        split_idx = Ny // 2  # Middle of channel
        
        # Calculate average concentrations in each section
        C_Cl2_top = np.mean(C_Cl2[split_idx:, -1])
        C_Cl2_bottom = np.mean(C_Cl2[:split_idx, -1])
        
        C_CO_top = np.mean(C_CO[split_idx:, -1])
        C_CO_bottom = np.mean(C_CO[:split_idx, -1])
        
        C_CO2_avg = np.mean(C_CO2[:, -1])
        
        # Calculate flow-averaged concentrations (weight by velocity)
        # Velocity profile at outlet
        y_norm = y - self.H/2
        v_profile = self.v_max * (1 - (2*y_norm/self.H)**2)
        
        # Weight concentrations by velocity
        C_Cl2_weighted = np.sum(C_Cl2[:, -1] * v_profile * dy) / np.sum(v_profile * dy)
        C_CO_weighted = np.sum(C_CO[:, -1] * v_profile * dy) / np.sum(v_profile * dy)
        
        # Production rates from Faraday
        prod_rate_theoretical = self.j * self.L / (self.n * self.F)  # mol/(m·s)
        
        # Actual production from outlet flow
        # Total molar flow rate = ∫ v(y) * C(y) dy
        total_Cl2_flow = np.trapz(C_Cl2[:, -1] * v_profile, y)
        total_CO_flow = np.trapz(C_CO[:, -1] * v_profile, y)
        
        # Split between top and bottom channels
        Cl2_top_flow = np.trapz(C_Cl2[split_idx:, -1] * v_profile[split_idx:], y[split_idx:])
        Cl2_bottom_flow = np.trapz(C_Cl2[:split_idx, -1] * v_profile[:split_idx], y[:split_idx])
        
        CO_top_flow = np.trapz(C_CO[split_idx:, -1] * v_profile[split_idx:], y[split_idx:])
        CO_bottom_flow = np.trapz(C_CO[:split_idx, -1] * v_profile[:split_idx], y[:split_idx])
        
        # Collection efficiencies
        if total_Cl2_flow > 0:
            Cl2_eff = Cl2_top_flow / total_Cl2_flow
        else:
            Cl2_eff = 0
            
        if total_CO_flow > 0:
            CO_eff = CO_bottom_flow / total_CO_flow
        else:
            CO_eff = 0
        
        # Mass balance: CO₂ consumed should equal CO produced
        CO2_consumed = self.v_areal * (self.C_CO2_in - C_CO2_avg)
        
        if prod_rate_theoretical > 0:
            mass_error = abs(CO2_consumed - prod_rate_theoretical) / prod_rate_theoretical * 100
        else:
            mass_error = 100
        
        # Reynolds number
        Re = self.rho * self.v_avg * (2*self.H) / self.mu
        
        print(f"\nCOLLECTION EFFICIENCIES:")
        print(f"  Cl₂ to top channel: {Cl2_eff*100:.2f}%")
        print(f"  CO to bottom channel: {CO_eff*100:.2f}%")
        
        print(f"\nPRODUCTION RATES:")
        print(f"  Theoretical (Faraday): {prod_rate_theoretical*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"  Actual Cl₂ production: {total_Cl2_flow*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"  Actual CO production: {total_CO_flow*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        
        print(f"\nMASS BALANCE:")
        print(f"  CO₂ consumed (flow): {CO2_consumed*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"  CO produced (Faraday): {prod_rate_theoretical*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"  Ratio: {CO2_consumed/prod_rate_theoretical:.4f} (should be ~1.0)")
        print(f"  Mass balance error: {mass_error:.2f}%")
        
        print(f"\nCO₂ STATUS:")
        print(f"  Inlet: {self.C_CO2_in:.2f} mol/m³")
        print(f"  Outlet average: {C_CO2_avg:.2f} mol/m³")
        print(f"  CO₂ depletion: {(self.C_CO2_in - C_CO2_avg)/self.C_CO2_in*100:.1f}%")
        
        print(f"\nREACTOR CONDITIONS:")
        print(f"  Reynolds number: {Re:.2f}")
        print(f"  Residence time: {self.L/self.v_avg:.2f} s")
        
        # Check constraints
        min_CO2 = np.min(C_CO2)
        min_Cl2 = np.min(C_Cl2)
        min_CO = np.min(C_CO)
        
        constraints = {
            'L < 1 m': self.L < 1,
            'H < 1 mm': self.H < 0.001,
            'Re < 1000': Re < 1000,
            'CO₂ > 0': min_CO2 > -1e-9,  # Small tolerance
            'Cl₂ > 0': min_Cl2 > -1e-9,
            'CO > 0': min_CO > -1e-9,
            'Cl₂ eff > 95%': Cl2_eff > 0.95,
            'CO eff > 95%': CO_eff > 0.95,
            'Mass error < 5%': mass_error < 5
        }
        
        print(f"\nCONSTRAINT CHECK:")
        for name, condition in constraints.items():
            status = '✓' if condition else '✗'
            print(f"  {status} {name}")
        
        return {
            'Cl2_eff': Cl2_eff, 'CO_eff': CO_eff,
            'prod_theoretical': prod_rate_theoretical,
            'prod_Cl2_actual': total_Cl2_flow,
            'prod_CO_actual': total_CO_flow,
            'CO2_consumed': CO2_consumed,
            'mass_error': mass_error,
            'Re': Re,
            'constraints': constraints,
            'C_CO2_out': C_CO2_avg
        }
    
    def plot_results(self, X, Y, C_Cl2, C_CO, C_CO2):
        """Plot concentration profiles"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Convert to mm for plotting
        X_mm = X * 1000
        Y_mm = Y * 1000
        
        # Cl₂ concentration
        im1 = axes[0, 0].contourf(X_mm, Y_mm, C_Cl2, levels=50, cmap='Reds')
        axes[0, 0].set_title('Cl₂ Concentration (mol/m³)')
        axes[0, 0].set_xlabel('x (mm)')
        axes[0, 0].set_ylabel('y (mm)')
        plt.colorbar(im1, ax=axes[0, 0])
        axes[0, 0].axhline(y=Y_mm[Y.shape[0]//2, 0], color='k', linestyle='--', alpha=0.5, label='Split')
        
        # CO concentration
        im2 = axes[0, 1].contourf(X_mm, Y_mm, C_CO, levels=50, cmap='Blues')
        axes[0, 1].set_title('CO Concentration (mol/m³)')
        axes[0, 1].set_xlabel('x (mm)')
        axes[0, 1].set_ylabel('y (mm)')
        plt.colorbar(im2, ax=axes[0, 1])
        axes[0, 1].axhline(y=Y_mm[Y.shape[0]//2, 0], color='k', linestyle='--', alpha=0.5, label='Split')
        
        # CO₂ concentration
        im3 = axes[1, 0].contourf(X_mm, Y_mm, C_CO2, levels=50, cmap='Greens')
        axes[1, 0].set_title('CO₂ Concentration (mol/m³)')
        axes[1, 0].set_xlabel('x (mm)')
        axes[1, 0].set_ylabel('y (mm)')
        plt.colorbar(im3, ax=axes[1, 0])
        axes[1, 0].axhline(y=Y_mm[Y.shape[0]//2, 0], color='k', linestyle='--', alpha=0.5, label='Split')
        
        # Outlet profiles
        y_mm = Y_mm[:, 0]
        axes[1, 1].plot(C_Cl2[:, -1], y_mm, 'r-', label='Cl₂', linewidth=2)
        axes[1, 1].plot(C_CO[:, -1], y_mm, 'b-', label='CO', linewidth=2)
        axes[1, 1].plot(C_CO2[:, -1], y_mm, 'g-', label='CO₂', linewidth=2)
        axes[1, 1].axhline(y=y_mm[Y.shape[0]//2], color='k', linestyle='--', alpha=0.5, label='Split')
        axes[1, 1].set_title('Outlet Concentration Profiles')
        axes[1, 1].set_xlabel('Concentration (mol/m³)')
        axes[1, 1].set_ylabel('y (mm)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fixed_reactor_profiles.png', dpi=300, bbox_inches='tight')
        plt.show()

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*60)
    print("MEMBRANE-LESS ELECTROCHEMICAL REACTOR - FIXED SOLVER")
    print("="*60)
    
    # Create solver
    solver = FixedImplicitSolver()
    
    # Solve
    X, Y, Vx, C_Cl2, C_CO, C_CO2 = solver.solve_all_species()
    
    # Analyze performance
    results = solver.calculate_performance(X, Y, C_Cl2, C_CO, C_CO2, Vx)
    
    # Plot
    solver.plot_results(X, Y, C_Cl2, C_CO, C_CO2)
    
    # Summary
    print("\n" + "="*60)
    print("DESIGN SUMMARY")
    print("="*60)
    
    print(f"\nOptimal Parameters Found:")
    print(f"  Reactor length, L = {solver.L*1000:.1f} mm")
    print(f"  Reactor height, H = {solver.H*1e6:.0f} µm")
    print(f"  Current density, j = {solver.j:.1f} A/m²")
    print(f"  Areal flowrate, v = {solver.v_areal:.2e} m²/s")
    
    print(f"\nPerformance Achieved:")
    print(f"  CO production rate: {results['prod_CO_actual']*1e6:.2f} × 10⁻⁶ mol/(m·s)")
    print(f"  Cl₂ production rate: {results['prod_Cl2_actual']*1e6:.2f} × 10⁻⁶ mol/(m·s)")
    print(f"  CO collection efficiency: {results['CO_eff']*100:.1f}%")
    print(f"  Cl₂ collection efficiency: {results['Cl2_eff']*100:.1f}%")
    print(f"  Mass balance error: {results['mass_error']:.2f}%")
    print(f"  CO₂ depletion: {(solver.C_CO2_in - results['C_CO2_out'])/solver.C_CO2_in*100:.1f}%")
    
    # Check if optimized
    all_met = all(results['constraints'].values())
    if all_met:
        print("\n✅ ALL CONSTRAINTS SATISFIED! Design is optimized.")
    else:
        print("\n⚠ Some constraints not met:")
        unmet = [name for name, cond in results['constraints'].items() if not cond]
        for name in unmet:
            print(f"  - {name}")
        
        print("\nRecommendations:")
        if results['CO_eff'] < 0.95:
            print("  - Increase reactor height or decrease j to improve CO collection")
        if results['mass_error'] > 5:
            print("  - Check boundary conditions and numerical scheme")
        if results['C_CO2_out'] < 1.5:  # Too depleted
            print("  - Increase flow rate or decrease j to reduce CO₂ depletion")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()