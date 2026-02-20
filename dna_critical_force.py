import nbformat as nbf
import os

def create_dna_critical_force_notebook(target_path):
    nb = nbf.v4.new_notebook()

    # Title and Introduction
    title_md = """# DNA Thermodynamics: Calculating Critical Forces
This notebook calculates the critical forces for three different DNA processes: **Unzipping**, **Peeling**, and **Internal Melting**, based on the SantaLucia energy data and the Worm-Like Chain (WLC) model.

## Physical Parameters
* **Temperature (T):** 310.15 K
* **Energy Data (SantaLucia):** 
    * $h_{bp}^0 = -7.8$ kcal/mol
    * $s_{bp}^0 = -21.0$ cal/(K·mol)
    * $g_{bp}^0 \approx -1.28$ kcal/mol (Binding energy)
* **WLC Model Parameters:**
    * **dsDNA:** $A_{ds} = 50$ nm, $L_{ds} = 0.34$ nm (per base pair)
    * **ssDNA:** $A_{ss} = 1$ nm, $L_{ss} = 0.7$ nm (per nucleotide)
"""

    # Equations and Theoretical Background
    equations_md = r"""## Force-Extension Relations
The force-extension curve for a WLC model is given by:
$$ \frac{fA}{k_B T} = \frac{x}{L} + \frac{1}{4(1-x/L)^2} - \frac{1}{4} $$
The conformational free energy $\Phi(F)$ as a function of force is the integral of the extension:
$$ \Phi(F) = \int_0^F x(f) df $$
This can be calculated via the Legendre transform $G(F) = G(x) - Fx$:
$$ \Phi(F) = Fx(F) - \int_0^{x(F)} f(x') dx' $$
Where the integral of the force is:
$$ \int_0^x f(x') dx' = \frac{L k_B T}{A} \left[ \frac{1}{2} \left(\frac{x}{L}\right)^2 + \frac{1}{4(1-x/L)} - \frac{x}{4L} - \frac{1}{4} \right] $$

## Critical Force Conditions
We define $g^0 = -g_{bp}^0$ as the energy required to break one base pair (positive value).
1. **Unzipping (Eq 1):** $g^0 = 2\Phi_{ss}(F_c)$
2. **Peeling (Eq 2):** $g^0 + \Phi_{ds}(F_c) = \Phi_{ss}(F_c)$
3. **Internal Melting / Unzipping Variant (Eq 3):** $g^0 + \Phi_{ds}(F_c) = 2\Phi_{ss}(F_c/2)$
"""

    # Implementation Cell
    code_cell = """import numpy as np
from scipy.optimize import fsolve, root_scalar
import matplotlib.pyplot as plt

# Constants
KB = 1.380649e-23  # J/K
NA = 6.02214076e23  # mol^-1
CAL_TO_J = 4.184
KCAL_TO_J = 4184
T = 310.15  # K

# SantaLucia Energy
h0_kcal = -7.8
s0_cal = -21.0
g0_kcal = h0_kcal - T * (s0_cal / 1000.0)
# Convert kcal/mol to pN*nm (10^-21 J)
# Energy per molecule in Joules: (g0 * KCAL_TO_J) / NA
# Energy in pN*nm: (Energy_J) * 1e21
kcal_mol_to_pnnm = (KCAL_TO_J / NA) * 1e21
g0_pnnm = -g0_kcal * kcal_mol_to_pnnm # Magnitude of binding energy

# kBT in pN*nm
kBT = (KB * T) * 1e21

print(f"Calculated g0: {g0_kcal:.4f} kcal/mol")
print(f"Energy to unzip (g0): {g0_pnnm:.4f} pN*nm")
print(f"kBT: {kBT:.4f} pN*nm")

# WLC Model functions
def get_force(x_norm, A, L, T):
    \"\"\"WLC force given normalized extension x/L\"\"\"
    return (kBT / A) * (x_norm + 1/(4*(1-x_norm)**2) - 0.25)

def solve_extension(f, A, L):
    \"\"\"Solve for extension x given force f\"\"\"
    if f <= 0: return 0.0
    func = lambda z: get_force(z, A, L, T) - f
    # Initial guess based on f ~ kBT/A * (1/4(1-z)^2) => (1-z)^2 ~ kBT/(4Af) => z ~ 1 - sqrt(kBT/4Af)
    guess = 1.0 - np.sqrt(kBT / (4 * A * f + kBT))
    z_sol = fsolve(func, guess)[0]
    return z_sol * L

def get_phi(f, A, L):
    \"\"\"Calculate Phi(f) = integral of x df from 0 to f\"\"\"
    if f <= 0: return 0.0
    x = solve_extension(f, A, L)
    z = x / L
    # Integral of f(x) dx
    int_f_dx = (L * kBT / A) * (0.5 * z**2 + 1/(4*(1-z)) - 0.25 * z - 0.25)
    # Phi = f*x - int f dx
    return f * x - int_f_dx

# Thermodynamic conditions (find zero of these functions)
def cond1(fc):
    # Unzipping: g0 = 2 * Phi_ss(fc)
    return g0_pnnm - 2 * get_phi(fc, 1.0, 0.7)

def cond2(fc):
    # Peeling: g0 + Phi_ds(fc) = Phi_ss(fc)
    return g0_pnnm + get_phi(fc, 50.0, 0.34) - get_phi(fc, 1.0, 0.7)

def cond3(fc):
    # Internal Melting: g0 + Phi_ds(fc) = 2 * Phi_ss(fc/2)
    return g0_pnnm + get_phi(fc, 50.0, 0.34) - 2 * get_phi(fc/2, 1.0, 0.7)

# Solve for critical forces
fc1 = root_scalar(cond1, bracket=[0.1, 100]).root
fc2 = root_scalar(cond2, bracket=[0.1, 100]).root
fc3 = root_scalar(cond3, bracket=[0.1, 100]).root

print(f"\\nCritical Forces:")
print(f"1. Unzipping (Eq 1):  {fc1:.4f} pN")
print(f"2. Peeling   (Eq 2):  {fc2:.4f} pN")
print(f"3. Melting   (Eq 3):  {fc3:.4f} pN")
"""

    # Visualization Cell
    plot_cell = """# Visualize the energy balance
forces = np.linspace(0.1, 40, 100)
phi_ss_vals = [get_phi(f, 1.0, 0.7) for f in forces]
phi_ds_vals = [get_phi(f, 50.0, 0.34) for f in forces]
phi_ss_half_vals = [get_phi(f/2, 1.0, 0.7) for f in forces]

plt.figure(figsize=(10, 6))
plt.axhline(y=g0_pnnm, color='k', linestyle='--', label=f'g0 ({g0_pnnm:.2f} pN*nm)')

# Plot LHS vs RHS for each condition to see intersections
plt.plot(forces, [2*p for p in phi_ss_vals], label='2 * Phi_ss(F)')
plt.plot(forces, [p_ss - p_ds for p_ss, p_ds in zip(phi_ss_vals, phi_ds_vals)], label='Phi_ss(F) - Phi_ds(F)')
plt.plot(forces, [2*p_half - p_ds for p_half, p_ds in zip(phi_ss_half_vals, phi_ds_vals)], label='2 * Phi_ss(F/2) - Phi_ds(F)')

plt.xlabel('Force (pN)')
plt.ylabel('Energy per base pair (pN*nm)')
plt.title('Energy Balance for DNA Transitions')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 20)
plt.show()
"""

    nb.cells.extend([
        nbf.v4.new_markdown_cell(title_md),
        nbf.v4.new_markdown_cell(equations_md),
        nbf.v4.new_code_cell(code_cell),
        nbf.v4.new_code_cell(plot_cell)
    ])

    with open(target_path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    
    print(f"Notebook created at {target_path}")

if __name__ == "__main__":
    target = os.path.join(r"e:\李修凡的资料\博四（上）\Course\PC5213\code\course-PC5213", "dna_critical_force.ipynb")
    create_dna_critical_force_notebook(target)
