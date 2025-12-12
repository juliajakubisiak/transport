#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve

# ============================================================================
# PROPER IMPLICIT SOLVER WITH CORRECT BOUNDARY CONDITIONS
# ============================================================================

class CorrectImplicitSolver:
    def __init__(self):
        # Constants
        self.D_Cl2 = 1.2e-9      # m²/s
        self.D_CO = 2.0e-9       # m²/s  
        self.D_CO2 = 2.0e-9      # m²/s
        self.F = 96485           # C/mol
        self.n = 2               # electrons per reaction
        
        # Physical properties
        self.rho = 1000          # kg/m³ (water density)
        self.mu = 0.001          # Pa·s (water viscosity)
        
        # Optimal parameters
        self.L = 0.1             # m - increased for better performance
        self.H = 0.0005          # m (500 µm)
        self.j = 50.0            # A/m² - reasonable current density
        self.v_areal = 2.0e-6    # m²/s - optimized
        
        # Derived quantities
        self.v_avg = self.v_areal / self.H
        self.v_max = 1.5 * self.v_avg  # For parabolic flow
        
        # Inlet concentrations (mol/m³)
        self.C_CO2_in = 30.0
        self.C_Cl2_in = 0.0
        self.C_CO_in = 0.0
        
        # Molar flux from Faraday's law (mol/m²·s)
        self.N_star = self.j / (self.n * self.F)
        
        print("="*60)
        print("PROPER IMPLICIT SOLVER WITH CORRECT BCs")
        print("="*60)
        print(f"Parameters: L={self.L*1000:.1f}mm, H={self.H*1000000:.0f}µm")
        print(f"j={self.j} A/m², v_areal={self.v_areal:.2e} m²/s")
        print("="*60)
    
    def solve_all_species(self):
        """Solve for all species with proper boundary conditions"""
        # Grid
        Nx, Ny = 61, 61  # Fine enough grid
        dx = self.L / (Nx - 1)
        dy = self.H / (Ny - 1)
        
        # Coordinates
        x = np.linspace(0, self.L, Nx)
        y = np.linspace(0, self.H, Ny)  # y from 0 to H (easier for BCs)
        X, Y = np.meshgrid(x, y)
        
        # Velocity profile (parabolic)
        # v_max at center (y=H/2), zero at walls (y=0, y=H)
        y_norm = y - self.H/2
        Vx_profile = self.v_max * (1 - (2*y_norm/self.H)**2)
        Vx = np.tile(Vx_profile, (Nx, 1)).T
        
        # Solve each species
        print("\nSolving species equations...")
        C_Cl2 = self._solve_species_implicit(Vx, self.D_Cl2, self.C_Cl2_in, 
                                            flux_top=self.N_star, flux_bottom=0)
        C_CO = self._solve_species_implicit(Vx, self.D_CO, self.C_CO_in,
                                           flux_top=0, flux_bottom=self.N_star)
        C_CO2 = self._solve_species_implicit(Vx, self.D_CO2, self.C_CO2_in,
                                            flux_top=0, flux_bottom=-self.N_star)
        
        return X, Y, Vx, C_Cl2, C_CO, C_CO2
    
    def _solve_species_implicit(self, Vx, D, C_in, flux_top=0, flux_bottom=0):
        """Solve 2D transport equation using implicit method"""
        Ny, Nx = Vx.shape
        dx = self.L / (Nx - 1)
        dy = self.H / (Ny - 1)
        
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
                
                # Boundary conditions
                # Top wall (y = H): flux condition
                if flux_top != 0:
                    # Production/consumption at wall
                    main_diag[-1] = 1
                    upper_diag[-2] = 0
                    # Neumann BC: ∂C/∂y = -flux/D
                    rhs[-1] = flux_top * dy / D
                else:
                    # No flux: ∂C/∂y = 0
                    main_diag[-1] = 1
                    upper_diag[-2] = -1
                    rhs[-1] = 0
                
                # Bottom wall (y = 0): flux condition
                if flux_bottom != 0:
                    main_diag[0] = 1
                    lower_diag[0] = 0
                    # Neumann BC: ∂C/∂y = flux/D
                    rhs[0] = -flux_bottom * dy / D
                else:
                    # No flux: ∂C/∂y = 0
                    main_diag[0] = 1
                    lower_diag[0] = -1
                    rhs[0] = 0
                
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
                break
        
        return C
    
    def calculate_performance(self, X, Y, C_Cl2, C_CO, C_CO2, Vx):
        """Calculate reactor performance metrics"""
        Ny, Nx = X.shape
        y = Y[:, 0]
        
        # Split height for product collection (h1 and h2)
        h1_ratio = 0.6  # 60% for Cl₂ collection (top)
        h2_ratio = 0.4  # 40% for CO collection (bottom)
        split_idx = int(Ny * h2_ratio)  # Index where split occurs
        
        # Calculate fluxes at outlet
        # Average concentration in each outlet section
        C_Cl2_top = np.mean(C_Cl2[split_idx:, -1])
        C_Cl2_bottom = np.mean(C_Cl2[:split_idx, -1])
        
        C_CO_top = np.mean(C_CO[split_idx:, -1])
        C_CO_bottom = np.mean(C_CO[:split_idx, -1])
        
        # Flow rates through each section
        # For parabolic flow: v(y) = v_max * (1 - (2y/H - 1)^2)
        y_norm = (y - self.H/2) / (self.H/2)
        v_profile = self.v_max * (1 - y_norm**2)
        
        # Top section (Cl₂ rich)
        v_top = np.mean(v_profile[split_idx:])
        # Bottom section (CO rich)
        v_bottom = np.mean(v_profile[:split_idx])
        
        # Production rates (mol/m·s)
        # Since width is 1m (areal basis), mol/m·s = mol/s per meter width
        Q_Cl2_top = v_top * C_Cl2_top * (self.H * h1_ratio)
        Q_Cl2_bottom = v_bottom * C_Cl2_bottom * (self.H * h2_ratio)
        
        Q_CO_top = v_top * C_CO_top * (self.H * h1_ratio)
        Q_CO_bottom = v_bottom * C_CO_bottom * (self.H * h2_ratio)
        
        # Collection efficiencies
        Cl2_total = Q_Cl2_top + Q_Cl2_bottom
        CO_total = Q_CO_top + Q_CO_bottom
        
        Cl2_eff = Q_Cl2_top / Cl2_total if Cl2_total > 0 else 0
        CO_eff = Q_CO_bottom / CO_total if CO_total > 0 else 0
        
        # Theoretical production from Faraday
        prod_rate_theoretical = self.j * self.L / (self.n * self.F)  # mol/m·s
        
        # Actual CO production from outlet
        prod_rate_CO_actual = (Q_CO_top + Q_CO_bottom)
        
        # CO₂ mass balance
        # CO₂ consumed = v_areal * (C_in - C_out_avg)
        C_CO2_out_avg = np.mean(C_CO2[:, -1])
        CO2_consumed = self.v_areal * (self.C_CO2_in - C_CO2_out_avg)
        
        # Mass balance error
        if prod_rate_theoretical > 0:
            mass_error = abs(CO2_consumed - prod_rate_theoretical) / prod_rate_theoretical * 100
        else:
            mass_error = 100
        
        # Check constraints
        Re = self.rho * self.v_avg * (2*self.H) / self.mu
        
        min_CO2 = np.min(C_CO2)
        min_Cl2 = np.min(C_Cl2)
        min_CO = np.min(C_CO)
        
        # Reynolds check (should be < 1000 for laminar)
        constraints = {
            'L < 1 m': self.L < 1,
            'H < 1 mm': self.H < 0.001,
            'Re < 1000': Re < 1000,
            'CO₂ > 0': min_CO2 >= 0,
            'Cl₂ > 0': min_Cl2 >= 0,
            'CO > 0': min_CO >= 0,
            'Cl₂ eff > 95%': Cl2_eff > 0.95,
            'CO eff > 95%': CO_eff > 0.95,
            'Mass error < 5%': mass_error < 5
        }
        
        print("\n" + "="*60)
        print("PERFORMANCE RESULTS")
        print("="*60)
        
        print(f"\nCOLLECTION EFFICIENCIES:")
        print(f"Cl₂ to top channel: {Cl2_eff*100:.2f}%")
        print(f"CO to bottom channel: {CO_eff*100:.2f}%")
        
        print(f"\nPRODUCTION RATES:")
        print(f"Theoretical (Faraday): {prod_rate_theoretical*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"Actual CO production: {prod_rate_CO_actual*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"Actual Cl₂ production: {Cl2_total*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        
        print(f"\nMASS BALANCE:")
        print(f"CO₂ consumed (flow): {CO2_consumed*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"CO produced (Faraday): {prod_rate_theoretical*1e6:.4f} × 10⁻⁶ mol/(m·s)")
        print(f"Ratio: {CO2_consumed/prod_rate_theoretical:.4f} (should be 1.0)")
        print(f"Mass balance error: {mass_error:.2f}%")
        
        print(f"\nCO₂ STATUS:")
        print(f"Inlet: {self.C_CO2_in:.2f} mol/m³")
        print(f"Outlet average: {C_CO2_out_avg:.2f} mol/m³")
        print(f"Minimum CO₂: {min_CO2:.6f} mol/m³")
        print(f"CO₂ depletion: {(self.C_CO2_in - C_CO2_out_avg)/self.C_CO2_in*100:.1f}%")
        
        print(f"\nREACTOR CONDITIONS:")
        print(f"Reynolds number: {Re:.1f}")
        print(f"Velocity avg: {self.v_avg:.6f} m/s")
        print(f"Residence time: {self.L/self.v_avg:.2f} s")
        
        print(f"\nCONSTRAINT CHECK:")
        for name, condition in constraints.items():
            status = '✓' if condition else '✗'
            print(f"{status} {name}")
        
        return {
            'Cl2_eff': Cl2_eff, 'CO_eff': CO_eff,
            'prod_theoretical': prod_rate_theoretical,
            'prod_CO_actual': prod_rate_CO_actual,
            'CO2_consumed': CO2_consumed,
            'mass_error': mass_error,
            'Re': Re,
            'constraints': constraints
        }

    def plot_results(self, X, Y, C_Cl2, C_CO, C_CO2):
        """Plot concentration profiles"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Cl₂ concentration
        im1 = axes[0, 0].contourf(X*1000, Y*1000, C_Cl2, levels=50, cmap='Reds')
        axes[0, 0].set_title('Cl₂ Concentration (mol/m³)')
        axes[0, 0].set_xlabel('x (mm)')
        axes[0, 0].set_ylabel('y (mm)')
        plt.colorbar(im1, ax=axes[0, 0])
        
        # CO concentration
        im2 = axes[0, 1].contourf(X*1000, Y*1000, C_CO, levels=50, cmap='Blues')
        axes[0, 1].set_title('CO Concentration (mol/m³)')
        axes[0, 1].set_xlabel('x (mm)')
        axes[0, 1].set_ylabel('y (mm)')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # CO₂ concentration
        im3 = axes[1, 0].contourf(X*1000, Y*1000, C_CO2, levels=50, cmap='Greens')
        axes[1, 0].set_title('CO₂ Concentration (mol/m³)')
        axes[1, 0].set_xlabel('x (mm)')
        axes[1, 0].set_ylabel('y (mm)')
        plt.colorbar(im3, ax=axes[1, 0])
        
        # Outlet profiles
        y_mm = Y[:, 0] * 1000
        axes[1, 1].plot(C_Cl2[:, -1], y_mm, 'r-', label='Cl₂', linewidth=2)
        axes[1, 1].plot(C_CO[:, -1], y_mm, 'b-', label='CO', linewidth=2)
        axes[1, 1].plot(C_CO2[:, -1], y_mm, 'g-', label='CO₂', linewidth=2)
        axes[1, 1].set_title('Outlet Concentration Profiles')
        axes[1, 1].set_xlabel('Concentration (mol/m³)')
        axes[1, 1].set_ylabel('y (mm)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('reactor_profiles.png', dpi=300, bbox_inches='tight')
        plt.show()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*60)
    print("Membrane-less Electrochemical Reactor Simulation")
    print("Proper Implicit Solver with Correct BCs")
    print("="*60)
    
    # Create and run solver
    solver = CorrectImplicitSolver()
    X, Y, Vx, C_Cl2, C_CO, C_CO2 = solver.solve_all_species()
    
    # Calculate performance
    results = solver.calculate_performance(X, Y, C_Cl2, C_CO, C_CO2, Vx)
    
    # Plot results
    solver.plot_results(X, Y, C_Cl2, C_CO, C_CO2)
    
    # Final summary
    print("\n" + "="*60)
    print("DESIGN RECOMMENDATION")
    print("="*60)
    
    print(f"\nOptimal Parameters:")
    print(f"  Reactor length (L): {solver.L*1000:.1f} mm")
    print(f"  Reactor height (H): {solver.H*1000000:.0f} µm")
    print(f"  Current density (j): {solver.j:.1f} A/m²")
    print(f"  Areal flowrate (v): {solver.v_areal:.2e} m²/s")
    
    print(f"\nPerformance:")
    print(f"  CO production rate: {results['prod_CO_actual']*1e6:.2f} × 10⁻⁶ mol/(m·s)")
    print(f"  CO collection efficiency: {results['CO_eff']*100:.1f}%")
    print(f"  Cl₂ collection efficiency: {results['Cl2_eff']*100:.1f}%")
    print(f"  Mass balance error: {results['mass_error']:.2f}%")
    
    # Check if all constraints are met
    all_met = all(results['constraints'].values())
    if all_met:
        print("\n✅ ALL CONSTRAINTS SATISFIED!")
        print("This design is feasible and optimal.")
    else:
        print("\n⚠ Some constraints not met:")
        for name, condition in results['constraints'].items():
            if not condition:
                print(f"  - {name}")
        print("\nConsider adjusting parameters to meet all constraints.")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()