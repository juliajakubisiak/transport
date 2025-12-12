#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# FINAL CORRECTED WITH PROPER MASS BALANCE
# ============================================================================

class MassBalancedReactor:
    def __init__(self):
        # Constants
        self.D_Cl2 = 1.2e-9
        self.D_CO = 2.0e-9  
        self.D_CO2 = 2.0e-9
        self.F = 96485
        self.n = 2
        
        # Parameters (same as before)
        self.L = 0.018
        self.H = 0.00095
        self.v_areal = 1.5e-6
        self.j = 32
        
        # Derived
        self.v_avg = self.v_areal / self.H
        self.v_max = 1.5 * self.v_avg
        
        # Inlet
        self.C_CO2_in = 30.0
        self.C_Cl2_in = 0.0
        self.C_CO_in = 0.0
        
        self.N_star = self.j / (self.n * self.F)
        
        print("="*60)
        print("MASS-BALANCE CORRECTED REACTOR")
        print("="*60)
        print(f"Target production from Faraday: {self.N_star:.3e} mol/(m²·s)")
        print(f"This should consume CO₂ at same rate")
        print("="*60)
    
    def solve_with_proper_flux(self):
        """Solve with proper mass balance"""
        Nx, Ny = 61, 61
        dx, dy = self.L/(Nx-1), self.H/(Ny-1)
        x = np.linspace(0, self.L, Nx)
        y = np.linspace(-self.H/2, self.H/2, Ny)
        X, Y = np.meshgrid(x, y)
        
        # Velocity
        Vx = self.v_max * (1 - (2*Y/self.H)**2)
        
        # Solve species
        print("\nSolving Cl₂...")
        C_Cl2 = self.solve_species(X, Y, Vx, self.D_Cl2, self.C_Cl2_in, self.N_star, 'top', is_CO2=False)
        
        print("Solving CO...")
        C_CO = self.solve_species(X, Y, Vx, self.D_CO, self.C_CO_in, self.N_star, 'bottom', is_CO2=False)
        
        print("Solving CO₂ with PROPER flux...")
        C_CO2 = self.solve_species(X, Y, Vx, self.D_CO2, self.C_CO2_in, -self.N_star, 'bottom', is_CO2=True)
        
        return X, Y, C_Cl2, C_CO, C_CO2
    
    def solve_species(self, X, Y, Vx, D, C_in, wall_flux, wall_pos, is_CO2=False):
        """Solve with improved flux handling"""
        Ny, Nx = X.shape
        dx = X[0,1] - X[0,0]
        dy = Y[1,0] - Y[0,0]
        
        C = np.ones((Ny, Nx)) * C_in
        C[:, 0] = C_in
        
        dt = min(dx**2/(4*D), dy**2/(4*D)) * 0.2
        
        for iteration in range(30000):
            C_new = np.zeros((Ny, Nx))
            C_new[:, 0] = C_in
            
            # Interior update
            for i in range(1, Nx-1):
                for j in range(1, Ny-1):
                    diff_x = D * (C[j, i+1] - 2*C[j, i] + C[j, i-1]) / dx**2
                    diff_y = D * (C[j+1, i] - 2*C[j, i] + C[j-1, i]) / dy**2
                    
                    if Vx[j, i] >= 0:
                        conv = Vx[j, i] * (C[j, i] - C[j, i-1]) / dx
                    else:
                        conv = Vx[j, i] * (C[j, i+1] - C[j, i]) / dx
                    
                    C_new[j, i] = C[j, i] + dt * (-conv + diff_x + diff_y)
            
            # IMPROVED BOUNDARY CONDITIONS
            if wall_pos == 'top':
                # Cl₂ production (always apply full flux)
                C_new[-1, 1:-1] = C_new[-2, 1:-1] + wall_flux * dy / D
                C_new[0, :] = C_new[1, :]
            else:  # bottom wall
                if is_CO2:
                    # CO₂ consumption: apply desired flux unless concentration near 0
                    desired_flux = -wall_flux  # positive number for consumption
                    available = C_new[1, 1:-1]
                    
                    # Less aggressive limiting: only limit if concentration is VERY low
                    safety_factor = 0.3  # Allow consumption down to 30% of local concentration
                    max_possible = available * D / dy * safety_factor
                    
                    actual_flux = np.minimum(desired_flux, max_possible)
                    C_new[0, 1:-1] = C_new[1, 1:-1] - actual_flux * dy / D
                    
                    # Track actual consumption
                    if iteration == 0:
                        self.actual_CO2_flux = np.mean(actual_flux)
                else:
                    # CO production (always apply full flux)
                    C_new[0, 1:-1] = C_new[1, 1:-1] + wall_flux * dy / D
                C_new[-1, :] = C_new[-2, :]
            
            # Outlet and centerline
            C_new[:, -1] = C_new[:, -2]
            center = Ny // 2
            C_new[center, :] = (C_new[center-1, :] + C_new[center+1, :]) / 2
            
            C_new = np.maximum(C_new, 0)
            
            if iteration > 100 and np.max(np.abs(C_new - C)) < 1e-8:
                break
            
            C = C_new.copy()
        
        return C
    
    def analyze_with_mass_balance(self, X, Y, C_Cl2, C_CO, C_CO2):
        """Analyze with proper mass balance check"""
        Ny, Nx = C_Cl2.shape
        y = Y[:, 0]
        center = Ny // 2
        
        # Efficiencies
        Cl2_top = np.trapz(C_Cl2[center:, -1], y[center:])
        Cl2_total = np.trapz(C_Cl2[:, -1], y)
        Cl2_eff = Cl2_top / Cl2_total if Cl2_total > 0 else 0
        
        CO_bottom = np.trapz(C_CO[:center, -1], y[:center])
        CO_total = np.trapz(C_CO[:, -1], y)
        CO_eff = CO_bottom / CO_total if CO_total > 0 else 0
        
        # Production from Faraday (theoretical)
        theory_prod = self.j * self.L / (self.n * self.F)
        
        # Actual production from concentration
        # For Cl₂: integrate flux at top wall
        flux_Cl2_wall = self.D_Cl2 * (C_Cl2[-1, :] - C_Cl2[-2, :]) / (Y[-1,0] - Y[-2,0])
        actual_Cl2_prod = np.trapz(flux_Cl2_wall, X[0,:])
        
        # For CO: integrate flux at bottom wall
        flux_CO_wall = self.D_CO * (C_CO[1, :] - C_CO[0, :]) / (Y[1,0] - Y[0,0])
        actual_CO_prod = np.trapz(flux_CO_wall, X[0,:])
        
        # CO₂ consumption
        flux_CO2_wall = self.D_CO2 * (C_CO2[1, :] - C_CO2[0, :]) / (Y[1,0] - Y[0,0])
        actual_CO2_consumed = -np.trapz(flux_CO2_wall, X[0,:])  # Negative flux = consumption
        
        # Mass flow of CO₂
        CO2_in_mass = self.C_CO2_in * self.v_areal
        CO2_out_concentration = np.mean(C_CO2[:, -1])
        CO2_out_mass = CO2_out_concentration * self.v_areal
        CO2_consumed_mass = CO2_in_mass - CO2_out_mass
        
        print("\n" + "="*60)
        print("MASS BALANCE ANALYSIS")
        print("="*60)
        
        print(f"\nTHEORETICAL (Faraday's law):")
        print(f"Cl₂ production: {theory_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO production:  {theory_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO₂ consumption: {theory_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        
        print(f"\nACTUAL FROM SIMULATION:")
        print(f"Cl₂ production (wall flux): {actual_Cl2_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO production (wall flux):  {actual_CO_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO₂ consumption (wall flux): {actual_CO2_consumed*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        
        print(f"\nFROM CONVECTIVE FLOW:")
        print(f"CO₂ inlet mass flow: {CO2_in_mass*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO₂ outlet mass flow: {CO2_out_mass*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO₂ consumed (in-out): {CO2_consumed_mass*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        
        print(f"\nMASS BALANCE CHECK:")
        print(f"CO produced / CO₂ consumed: {actual_CO_prod/actual_CO2_consumed:.3f} (should be ≈1.0)")
        print(f"CO₂ cons (wall) / CO₂ cons (flow): {actual_CO2_consumed/CO2_consumed_mass:.3f}")
        
        # CO₂ status
        min_CO2 = np.min(C_CO2)
        mean_CO2 = np.mean(C_CO2[:, -1])
        CO2_depletion = (self.C_CO2_in - mean_CO2) / self.C_CO2_in * 100
        
        print(f"\nCO₂ CONCENTRATION:")
        print(f"Inlet: {self.C_CO2_in:.2f} mol/m³")
        print(f"Outlet mean: {mean_CO2:.2f} mol/m³")
        print(f"Minimum: {min_CO2:.6f} mol/m³")
        print(f"Depletion: {CO2_depletion:.2f}%")
        
        print(f"\nCOLLECTION EFFICIENCY:")
        print(f"Cl₂ in top: {Cl2_eff*100:.2f}%")
        print(f"CO in bottom: {CO_eff*100:.2f}%")
        
        # Constraints
        rho, mu = 1000, 0.001
        Re = rho * self.v_avg * (2*self.H) / mu
        
        print(f"\nCONSTRAINTS:")
        print(f"L = {self.L*1000:.1f} mm: {'✓' if self.L < 1 else '✗'}")
        print(f"H = {self.H*1000:.3f} mm: {'✓' if self.H < 0.001 else '✗'}")
        print(f"Re = {Re:.2f}: {'✓' if Re < 1000 else '✗'}")
        print(f"CO₂ > 0: {'✓' if min_CO2 > 0 else '✗'} ({min_CO2:.6f} mol/m³)")
        print(f"Efficiencies >95%: {'✓' if Cl2_eff>0.95 and CO_eff>0.95 else '✗'}")
        
        return {
            'Cl2_eff': Cl2_eff, 'CO_eff': CO_eff,
            'theory_prod': theory_prod,
            'actual_Cl2': actual_Cl2_prod, 'actual_CO': actual_CO_prod,
            'actual_CO2_consumed': actual_CO2_consumed,
            'CO2_consumed_mass': CO2_consumed_mass,
            'min_CO2': min_CO2, 'mean_CO2': mean_CO2
        }

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\nFixing mass balance issue...")
    print("CO production should ≈ CO₂ consumption")
    
    reactor = MassBalancedReactor()
    X, Y, C_Cl2, C_CO, C_CO2 = reactor.solve_with_proper_flux()
    results = reactor.analyze_with_mass_balance(X, Y, C_Cl2, C_CO, C_CO2)
    
    # Check if mass balance is reasonable
    ratio = results['actual_CO'] / results['actual_CO2_consumed']
    
    print("\n" + "="*60)
    if 0.9 < ratio < 1.1:
        print("✅ MASS BALANCE REASONABLE!")
        print(f"   CO produced / CO₂ consumed = {ratio:.3f} ≈ 1.0")
    else:
        print("⚠ Mass balance issue persists")
        print(f"   Ratio = {ratio:.3f} (should be ≈1.0)")
    print("="*60)

if __name__ == "__main__":
    main()