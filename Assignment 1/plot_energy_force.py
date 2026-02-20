import json
import os

# Notebook structure
notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Force-Dependent Conformational Free Energy Analysis\n",
                "\n",
                "This notebook calculates and plots the force-dependent conformational free energy $\\Phi(F)$ for two systems:\n",
                "1. A rigid rod with length $b=5$ nm.\n",
                "2. A polymer with bending persistence length $A=0.8$ nm and contour length $L=35$ nm.\n",
                "\n",
                "The force range is from $0$ pN to $50$ pN.\n",
                "\n",
                "## Definitions\n",
                "The conformational free energy $\\Phi(F)$ (Gibbs free energy) is defined as:\n",
                "$$\n",
                "\\Phi(F) = -\\int_0^F \\langle x(f) \\rangle df\n",
                "$$\n",
                "Alternatively, using the Legendre transform of the Helmholtz free energy $\\mathcal{F}(x)$:\n",
                "$$\n",
                "\\Phi(F) = \\mathcal{F}(x(F)) - F \\cdot x(F)\n",
                "$$\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "# Constants\n",
                "T = 298.0  # Temperature in Kelvin\n",
                "kB_pN_nm = 0.01380649 * 1000 # kB is approx 0.0138 pN nm/K. Wait, let's use standard value.\n",
                "# kB = 1.38e-23 J/K\n",
                "# 300K => 4.14 pN nm\n",
                "# 298.15K => 4.114 pN nm\n",
                "kBT = 4.114  # pN nm\n",
                "print(f\"Theta (kBT) = {kBT} pN nm\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Rigid Rod\n",
                "For a rigid rod of length $b$ freely rotating in 3D under force $F$, the partition function is:\n",
                "$$\n",
                "Z(F) = \\frac{4\\pi \\sinh(\\beta F b)}{\\beta F b}\n",
                "$$\n",
                "The Gibbs free energy (relative to zero force) is:\n",
                "$$\n",
                "\\Phi(F) = -k_B T \\ln\\left( \\frac{Z(F)}{Z(0)} \\right) = -k_B T \\ln\\left( \\frac{\\sinh(\\beta F b)}{\\beta F b} \\right)\n",
                "$$"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def rigid_rod_energy(f, b, kbt):\n",
                "    \"\"\"\n",
                "    Calculate Phi(F) for a rigid rod.\n",
                "    f: Force (pN)\n",
                "    b: Length (nm)\n",
                "    kbt: Thermal energy (pN nm)\n",
                "    \"\"\"\n",
                "    beta = 1.0 / kbt\n",
                "    # Handle f=0 separately to avoid division by zero\n",
                "    # arg = beta * f * b\n",
                "    # Phi = -kBT * ln(sinh(arg)/arg)\n",
                "    \n",
                "    f = np.array(f, dtype=float)\n",
                "    phi = np.zeros_like(f)\n",
                "    \n",
                "    mask = f > 1e-6 # Tolerance for zero\n",
                "    \n",
                "    arg = beta * f[mask] * b\n",
                "    # sinh(x)/x is always positive for x>0\n",
                "    term = np.sinh(arg) / arg\n",
                "    phi[mask] = -kbt * np.log(term)\n",
                "    \n",
                "    # At f=0, limit is ln(1) = 0. phi[~mask] is already 0.\n",
                "    return phi\n",
                "\n",
                "# Parameters\n",
                "b_rod = 5.0  # nm\n",
                "f_vals = np.linspace(0, 50, 500)\n",
                "\n",
                "phi_rod = rigid_rod_energy(f_vals, b_rod, kBT)\n",
                "\n",
                "plt.figure(figsize=(8, 5))\n",
                "plt.plot(f_vals, phi_rod, label=f'Rigid Rod $b={b_rod}$ nm', color='blue')\n",
                "plt.xlabel('Force (pN)')\n",
                "plt.ylabel(r'Free Energy $\\Phi(F)$ (pN nm)')\n",
                "plt.title(r'Free Energy of Rigid Rod ($b=5$ nm)')\n",
                "plt.grid(True)\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Polymer (Worm-Like Chain)\n",
                "For a WLC with persistence length $A$ and contour length $L$, we use the Marko-Siggia approximation for the force-extension relationship:\n",
                "$$\n",
                "F(x) = \\frac{k_B T}{A} \\left[ \\frac{1}{4(1-x/L)^2} - \\frac{1}{4} + \\frac{x}{L} \\right]\n",
                "$$\n",
                "The Helmholtz free energy $\\mathcal{F}(x)$ is the work done to stretch the polymer to extension $x$:\n",
                "$$\n",
                "\\mathcal{F}(x) = \\int_0^x F(x') dx' = \\frac{k_B T L}{A} \\left[ \\frac{1}{4(1-x/L)} - \\frac{x}{4L} + \\frac{x^2}{2L^2} - \\frac{1}{4} \\right]\n",
                "$$\n",
                "The Gibbs free energy is:\n",
                "$$\n",
                "\\Phi(F) = \\mathcal{F}(x) - F \\cdot x\n",
                "$$\n",
                "where $x$ corresponds to the given $F$."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def wlc_analysis(A, L, kbt, f_max=50.0):\n",
                "    \"\"\"\n",
                "    Calculate F and Phi for WLC parametrically using x.\n",
                "    \"\"\"\n",
                "    # Create x values from 0 to slightly less than L\n",
                "    # We need to find x_max such that F(x_max) approx f_max\n",
                "    # Approximation for high force: F ~ kBT/4A * 1/(1-x/L)^2\n",
                "    # (1-x/L)^2 ~ kBT/4A F\n",
                "    # 1-x/L ~ sqrt(kBT/4AF)\n",
                "    # x/L ~ 1 - sqrt(kBT/4AF)\n",
                "    \n",
                "    # Let's generate points and just filter\n",
                "    x_normalized = np.linspace(0, 0.99, 10000)\n",
                "    x = x_normalized * L\n",
                "    \n",
                "    # Marko-Siggia Force\n",
                "    term1 = 1.0 / (4.0 * (1.0 - x_normalized)**2)\n",
                "    term2 = -0.25\n",
                "    term3 = x_normalized\n",
                "    \n",
                "    F_calc = (kbt / A) * (term1 + term2 + term3)\n",
                "    \n",
                "    # Helmholtz Free Energy F_helm(x)\n",
                "    # Integral: (kBT/A) * [ L/(4(1-u)) - x/4 + x^2/2L ] + C\n",
                "    # At x=0, Energy=0. C = -kBT*L/4A\n",
                "    \n",
                "    helm_term1 = L / (4.0 * (1.0 - x_normalized))\n",
                "    helm_term2 = -x / 4.0\n",
                "    helm_term3 = (x**2) / (2.0 * L)\n",
                "    constant = -L / 4.0\n",
                "    \n",
                "    F_helm = (kbt / A) * (helm_term1 + helm_term2 + helm_term3 + constant)\n",
                "    \n",
                "    # Gibbs Free Energy Phi = F_helm - F_calc * x\n",
                "    Phi = F_helm - F_calc * x\n",
                "    \n",
                "    # Filter for F <= f_max\n",
                "    mask = F_calc <= f_max * 1.05 # Go slightly over to interpolate if needed, or just clip plot\n",
                "    return F_calc[mask], Phi[mask]\n",
                "\n",
                "# Parameters\n",
                "A_poly = 0.8  # nm\n",
                "L_poly = 35.0  # nm\n",
                "\n",
                "f_wlc, phi_wlc = wlc_analysis(A_poly, L_poly, kBT, f_max=50.0)\n",
                "\n",
                "plt.figure(figsize=(8, 5))\n",
                "plt.plot(f_wlc, phi_wlc, label=f'WLC $A={A_poly}$ nm, $L={L_poly}$ nm', color='red')\n",
                "plt.xlim(0, 50)\n",
                "plt.xlabel('Force (pN)')\n",
                "plt.ylabel(r'Free Energy $\\Phi(F)$ (pN nm)')\n",
                "plt.title(r'Free Energy of WLC Polymer')\n",
                "plt.grid(True)\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Combined Comparison\n",
                "Comparing both systems on the same plot."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(10, 6))\n",
                "\n",
                "# Rigid Rod\n",
                "plt.plot(f_vals, phi_rod, label=f'Rigid Rod ($b={b_rod}$ nm)', color='blue')\n",
                "\n",
                "# WLC\n",
                "plt.plot(f_wlc, phi_wlc, label=f'WLC Polymer ($A={A_poly}$ nm, $L={L_poly}$ nm)', color='red')\n",
                "\n",
                "plt.xlim(0, 50)\n",
                "plt.xlabel('Force (pN)')\n",
                "plt.ylabel(r'Free Energy $\\Phi(F)$ (pN nm)')\n",
                "plt.title('Force-Dependent Conformational Free Energy')\n",
                "plt.legend()\n",
                "plt.grid(True)\n",
                "plt.show()"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("plot_energy.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("Notebook 'plot_energy.ipynb' has been generated.")
