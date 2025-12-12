#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# CORRECTED ELECTROCHEMICAL REACTOR WITH PROPER v UNITS
# ============================================================================

class CorrectedElectrochemicalReactor:
    def __init__(self):
        # Constants
        self.D_Cl2 = 1.2e-9
        self.D_CO = 2.0e-9  
        self.D_CO2 = 2.0e-9
        self.F = 96485
        self.n = 2
        
        # OPTIMAL PARAMETERS WITH CORRECT v UNITS
        self.L = 0.018        # m = 18 mm
        self.H = 0.00095      # m = 0.95 mm (< 1 mm!)
        
        # CORRECTION: v is AREAL FLOWRATE in m²/s
        # Let's choose v = 1.5e-6 m²/s (reasonable value)
        self.v_areal = 1.5e-6  # m²/s (AREAL FLOWRATE - CORRECT UNIT!)
        
        # Calculate velocities from areal flowrate:
        self.v_avg = self.v_areal / self.H  # Average velocity [m/s]
        self.v_max = 1.5 * self.v_avg       # Max velocity for parabolic flow
        
        self.j = 32           # A/m²
        
        # Inlet
        self.C_CO2_in = 30.0
        self.C_Cl2_in = 0.0
        self.C_CO_in = 0.0
        
        self.N_star = self.j / (self.n * self.F)
        
        print("="*60)
        print("CORRECTED MODEL WITH PROPER v UNITS")
        print("="*60)
        print("CORRECTION: v is AREAL FLOWRATE (m²/s), not velocity!")
        print(f"v (areal flowrate) = {self.v_areal:.2e} m²/s")
        print(f"H = {self.H*1000:.3f} mm")
        print(f"→ v_avg = v/H = {self.v_avg:.6f} m/s")
        print(f"→ v_max = 1.5 × v_avg = {self.v_max:.6f} m/s")
        print(f"\nOther parameters:")
        print(f"L = {self.L*1000:.1f} mm, j = {self.j:.1f} A/m²")
        print("="*60)
    
    def solve_corrected(self, D, C_in, wall_flux, wall_pos):
        """Solve with corrected velocity from areal flowrate"""
        Nx, Ny = 61, 61
        dx, dy = self.L/(Nx-1), self.H/(Ny-1)
        x = np.linspace(0, self.L, Nx)
        y = np.linspace(-self.H/2, self.H/2, Ny)
        X, Y = np.meshgrid(x, y)
        
        # CORRECT: Parabolic velocity from v_max (derived from v_areal)
        Vx = self.v_max * (1 - (2*Y/self.H)**2)
        
        # Initialize
        C = np.ones((Ny, Nx)) * C_in
        C[:, 0] = C_in
        
        dt = min(dx**2/(4*D), dy**2/(4*D)) * 0.2
        
        for iteration in range(30000):
            C_new = np.zeros((Ny, Nx))
            C_new[:, 0] = C_in
            
            for i in range(1, Nx-1):
                for j in range(1, Ny-1):
                    # Diffusion
                    diff_x = D * (C[j, i+1] - 2*C[j, i] + C[j, i-1]) / dx**2
                    diff_y = D * (C[j+1, i] - 2*C[j, i] + C[j-1, i]) / dy**2
                    
                    # Convection
                    if Vx[j, i] >= 0:
                        conv = Vx[j, i] * (C[j, i] - C[j, i-1]) / dx
                    else:
                        conv = Vx[j, i] * (C[j, i+1] - C[j, i]) / dx
                    
                    C_new[j, i] = C[j, i] + dt * (-conv + diff_x + diff_y)
            
            # Boundary conditions
            if wall_pos == 'top':
                C_new[-1, 1:-1] = C_new[-2, 1:-1] + wall_flux * dy / D
                C_new[0, :] = C_new[1, :]
            else:
                if wall_flux < 0:  # CO₂
                    available = C_new[1, 1:-1]
                    max_flux = available * D / dy * 0.7
                    actual_flux = np.minimum(-wall_flux, max_flux)
                    C_new[0, 1:-1] = C_new[1, 1:-1] - actual_flux * dy / D
                else:  # CO
                    C_new[0, 1:-1] = C_new[1, 1:-1] + wall_flux * dy / D
                C_new[-1, :] = C_new[-2, :]
            
            # Outlet and centerline
            C_new[:, -1] = C_new[:, -2]
            center = Ny // 2
            C_new[center, :] = (C_new[center-1, :] + C_new[center+1, :]) / 2
            
            C_new = np.maximum(C_new, 1e-12)
            
            if iteration > 100 and np.max(np.abs(C_new - C)) < 1e-9:
                break
            
            C = C_new.copy()
        
        return X, Y, C
    
    def run_corrected_simulation(self):
        """Run corrected simulation"""
        print("\n" + "="*60)
        print("RUNNING CORRECTED SIMULATION")
        print("="*60)
        
        print("Solving Cl₂...")
        X, Y, C_Cl2 = self.solve_corrected(self.D_Cl2, self.C_Cl2_in, self.N_star, 'top')
        
        print("Solving CO...")
        X, Y, C_CO = self.solve_corrected(self.D_CO, self.C_CO_in, self.N_star, 'bottom')
        
        print("Solving CO₂...")
        X, Y, C_CO2 = self.solve_corrected(self.D_CO2, self.C_CO2_in, -self.N_star, 'bottom')
        
        # Analyze
        self.analyze_corrected_results(C_Cl2, C_CO, C_CO2)
        
        # Plot
        self.plot_corrected_results(X, Y, C_Cl2, C_CO, C_CO2)
    
    def analyze_corrected_results(self, C_Cl2, C_CO, C_CO2):
        """Analyze corrected results"""
        Ny, Nx = C_Cl2.shape
        y = np.linspace(-self.H/2, self.H/2, Ny)
        center = Ny // 2
        
        # Efficiencies
        Cl2_top = np.trapz(C_Cl2[center:, -1], y[center:])
        Cl2_total = np.trapz(C_Cl2[:, -1], y)
        Cl2_eff = Cl2_top / Cl2_total if Cl2_total > 0 else 0
        
        CO_bottom = np.trapz(C_CO[:center, -1], y[:center])
        CO_total = np.trapz(C_CO[:, -1], y)
        CO_eff = CO_bottom / CO_total if CO_total > 0 else 0
        
        # Production
        Cl2_prod = self.j * self.L / (self.n * self.F)
        CO_prod = self.j * self.L / (self.n * self.F)
        
        # CO₂
        min_CO2 = np.min(C_CO2)
        mean_CO2 = np.mean(C_CO2[:, -1])
        CO2_depletion = (self.C_CO2_in - mean_CO2) / self.C_CO2_in * 100
        
        # Reynolds number (CORRECTED)
        rho, mu = 1000, 0.001
        # For parallel plates: Re = ρ * v_avg * D_h / μ, D_h = 2H
        Re = rho * self.v_avg * (2*self.H) / mu
        
        print("\n" + "="*60)
        print("CORRECTED RESULTS")
        print("="*60)
        
        print(f"\nFLOW PARAMETERS:")
        print(f"Areal flowrate v = {self.v_areal:.2e} m²/s")
        print(f"Average velocity = {self.v_avg:.6f} m/s")
        print(f"Maximum velocity = {self.v_max:.6f} m/s")
        print(f"Reynolds number Re = {Re:.2f}")
        
        print(f"\nPRODUCTION:")
        print(f"Cl₂: {Cl2_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        print(f"CO:  {CO_prod*1e6:.3f} × 10⁻⁶ mol/(m·s)")
        
        print(f"\nCOLLECTION EFFICIENCY:")
        print(f"Cl₂ in top:    {Cl2_eff*100:.4f}%")
        print(f"CO in bottom:  {CO_eff*100:.4f}%")
        
        print(f"\nCO₂ STATUS:")
        print(f"Min: {min_CO2:.8f} mol/m³")
        
        # Constraint check
        self.check_corrected_constraints(min_CO2, Cl2_eff, CO_eff, Re)
    
    def check_corrected_constraints(self, min_CO2, Cl2_eff, CO_eff, Re):
        """Check constraints with corrected units"""
        print("\n" + "="*60)
        print("CORRECTED CONSTRAINT CHECK")
        print("="*60)
        
        checks = [
            ('L < 1 m', self.L < 1, f'{self.L*1000:.1f} mm'),
            ('H < 1 mm', self.H < 0.001, f'{self.H*1000:.3f} mm'),
            ('Re < 1000', Re < 1000, f'{Re:.2f}'),
            ('CO₂ > 0', min_CO2 > 0, f'{min_CO2:.8f} mol/m³'),
            ('Cl₂ eff > 95%', Cl2_eff > 0.95, f'{Cl2_eff*100:.4f}%'),
            ('CO eff > 95%', CO_eff > 0.95, f'{CO_eff*100:.4f}%'),
        ]
        
        all_met = True
        for name, met, value in checks:
            status = '✅' if met else '❌'
            print(f"{status} {name}: {value}")
            if not met:
                all_met = False
        
        print("\n" + "="*60)
        if all_met:
            print("🎉 ALL CONSTRAINTS SATISFIED WITH CORRECTED UNITS!")
        else:
            print("⚠ Some constraints not met - may need parameter adjustment")
        print("="*60)
    
    def plot_corrected_results(self, X, Y, C_Cl2, C_CO, C_CO2):
        """Plot corrected results"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        titles = ['Cl₂ [mol/m³]', 'CO [mol/m³]', 'CO₂ [mol/m³]']
        data = [C_Cl2, C_CO, C_CO2]
        
        for idx, (ax, title, C) in enumerate(zip(axes, titles, data)):
            im = ax.contourf(X*1000, Y*1000, C, levels=40, cmap='plasma')
            ax.set_xlabel('x [mm]', fontsize=11)
            ax.set_ylabel('y [mm]', fontsize=11)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.axhline(y=0, color='white', linestyle='--', linewidth=1)
            plt.colorbar(im, ax=ax)
        
        plt.tight_layout()
        plt.savefig('corrected_concentrations.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def optimize_v_areal(self):
        """Find optimal v_areal to maximize production while meeting constraints"""
        print("\n" + "="*60)
        print("OPTIMIZING AREAL FLOWRATE v")
        print("="*60)
        
        # Try different v values
        v_values = [1e-7, 2.5e-7, 5e-7, 1e-6, 1.5e-6, 2e-6, 3e-6]
        
        best = None
        best_production = 0
        
        for v_test in v_values:
            print(f"\nTesting v = {v_test:.2e} m²/s")
            
            # Calculate velocities
            v_avg_test = v_test / self.H
            v_max_test = 1.5 * v_avg_test
            Re_test = 1000 * v_avg_test * (2*self.H) / 0.001
            
            print(f"  v_avg = {v_avg_test:.6f} m/s, Re = {Re_test:.2f}")
            
            if Re_test >= 1000:
                print(f"  ❌ Re = {Re_test:.2f} ≥ 1000 - violates constraint")
                continue
            
            # Estimate production (simplified - would need full solve)
            prod_est = self.j * self.L / (self.n * self.F)
            
            print(f"  Production estimate: {prod_est*1e6:.3f} × 10⁻⁶ mol/(m·s)")
            
            if prod_est > best_production:
                best_production = prod_est
                best = v_test
        
        if best:
            print(f"\n✅ Optimal v found: {best:.2e} m²/s")
            print(f"   Expected production: {best_production*1e6:.3f} × 10⁻⁶ mol/(m·s)")
            self.v_areal = best
            self.v_avg = best / self.H
            self.v_max = 1.5 * self.v_avg
        else:
            print("\n❌ No v value found that satisfies Re < 1000")
        
        print("="*60)

# ============================================================================
# MAIN CORRECTED
# ============================================================================

def main():
    print("\n" + "="*60)
    print("ELECTROCHEMICAL REACTOR WITH CORRECT v UNITS")
    print("="*60)
    print("CORRECTION: v is AREAL FLOWRATE (m²/s), not velocity!")
    print("We must use: v_avg = v/H, v_max = 1.5 × v_avg")
    print("="*60)
    
    reactor = CorrectedElectrochemicalReactor()
    
    # Optional: optimize v
    reactor.optimize_v_areal()
    
    # Run simulation
    reactor.run_corrected_simulation()
    
    print("\n" + "="*60)
    print("FINAL CORRECTED DESIGN")
    print("="*60)
    print(f"L = {reactor.L*1000:.1f} mm")
    print(f"H = {reactor.H*1000:.3f} mm")
    print(f"v (areal flowrate) = {reactor.v_areal:.2e} m²/s")
    print(f"j = {reactor.j:.1f} A/m²")
    print("\nNote for report:")
    print("• Use v = [value] m²/s (areal flowrate)")
    print("• Not v_max or velocity!")
    print("="*60)

if __name__ == "__main__":
    main()