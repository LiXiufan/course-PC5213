import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Spring-Dependent Conformational Free Energy Analysis\n",
                "\n",
                "This notebook calculates and plots the spring-dependent conformational free energy $\\Phi(R)$ for two systems constrained by a spring:\n",
                "1. A structural element (Rigid Rod) with length $b=5$ nm.\n",
                "2. A polymer (Worm-Like Chain) with persistence length $A=0.8$ nm and contour length $L=35$ nm.\n",
                "\n",
                "The system is coupled to a spring with constant $\\kappa = 2$ pN/nm. We analyze $\\Phi(R)$ as the trap position $R$ varies from $0.01$ nm to $50$ nm.\n",
                "\n",
                "## Theoretical Background\n",
                "The total free energy of the system in the presence of a spring trap centered at $R$ is:\n",
                "$$\n",
                "\\Phi^R(x) = \\mathcal{F}_{mol}(x) + \\frac{1}{2}\\kappa(x-R)^2\n",
                "$$\n",
                "where $\\mathcal{F}_{mol}(x) = \\int_0^x f_{mol}(x') dx'$ is the Helmholtz free energy of the molecule.\n",
                "\n",
                "The equilibrium free energy $\\Phi(R)$ is the minimum of this potential with respect to the extension $x$:\n",
                "$$\n",
                "\\Phi(R) = \\min_x \\left[ \\mathcal{F}_{mol}(x) + \\frac{1}{2}\\kappa(x-R)^2 \\right]\n",
                "$$\n",
                "The minimization condition $\\frac{\\partial \\Phi^R}{\\partial x} = 0$ implies force balance:\n",
                "$$\n",
                "f_{mol}(x^*) = \\kappa(R - x^*)\n",
                "$$"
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
                "from scipy.optimize import fsolve, minimize_scalar\n",
                "\n",
                "# Constants\n",
                "T = 298.0\n",
                "kBT = 4.114  # pN nm\n",
                "kappa = 2.0  # pN/nm\n",
                "\n",
                "# System Parameters\n",
                "b_rod = 5.0     # nm\n",
                "A_poly = 0.8    # nm\n",
                "L_poly = 35.0   # nm\n",
                "\n",
                "R_values = np.linspace(0.01, 50, 100)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Rigid Rod Analysis\n",
                "\n",
                "For a rigid rod, the extension $x$ is related to force $f$ via the Langevin function:\n",
                "$$\n",
                "\\frac{x}{b} = \\mathcal{L}(\\beta f b) = \\coth(\\beta f b) - \\frac{1}{\\beta f b}\n",
                "$$\n",
                "The Helmholtz free energy is obtained via the Legendre transform of the Gibbs free energy $G(f)$:\n",
                "$$\n",
                "G(f) = -k_B T \\ln \\left( \\frac{\\sinh(\\beta f b)}{\\beta f b} \\right)\n",
                "$$\n",
                "$$\n",
                "\\mathcal{F}_{rod}(x) = G(f(x)) + f(x) \\cdot x\n",
                "$$\n",
                "We solve for equilibrium by finding $f^*$ such that $f^* = \\kappa(R - x(f^*))$."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def solve_rigid_rod(R_vals, b, kbt, kap):\n",
                "    phi_list = []\n",
                "    beta = 1.0 / kbt\n",
                "    \n",
                "    for R in R_vals:\n",
                "        # Solve f - k*(R - x(f)) = 0\n",
                "        # x(f) = b * (coth(beta*f*b) - 1/(beta*f*b))\n",
                "        \n",
                "        def residual(f):\n",
                "            # Handle f -> 0 limit safely\n",
                "            if abs(f) < 1e-9:\n",
                "                 x = 0\n",
                "            else:\n",
                "                 xi = beta * f * b\n",
                "                 x = b * (1.0/np.tanh(xi) - 1.0/xi)\n",
                "            return f - kap * (R - x)\n",
                "        \n",
                "        # Initial guess: assume spring dominates or some small force\n",
                "        f_guess = 1.0\n",
                "        f_star = fsolve(residual, f_guess)[0]\n",
                "        \n",
                "        # Calculate Energy\n",
                "        # G(f) = -kBT * ln(sinh(xi)/xi)\n",
                "        if abs(f_star) < 1e-9:\n",
                "            x_star = 0\n",
                "            G_val = 0 # ln(1)=0\n",
                "        else:\n",
                "            xi = beta * f_star * b\n",
                "            x_star = b * (1.0/np.tanh(xi) - 1.0/xi)\n",
                "            term = np.sinh(xi) / xi\n",
                "            G_val = -kbt * np.log(term)\n",
                "            \n",
                "        F_helm = G_val + f_star * x_star\n",
                "        \n",
                "        Phi = F_helm + 0.5 * kap * (x_star - R)**2\n",
                "        phi_list.append(Phi)\n",
                "        \n",
                "    return np.array(phi_list)\n",
                "\n",
                "phi_rod = solve_rigid_rod(R_values, b_rod, kBT, kappa)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Polymer (WLC) Analysis\n",
                "\n",
                "For the WLC, we use the Marko-Siggia force formula $f(x)$ and its integrated free energy $\\mathcal{F}_{wlc}(x)$.\n",
                "$$\n",
                "\\mathcal{F}_{wlc}(x) = \\frac{k_B T L}{A} \\left[ \\frac{1}{4(1-x/L)} - \\frac{x}{4L} + \\frac{x^2}{2L^2} - \\frac{1}{4} \\right]\n",
                "$$\n",
                "We minimize $\\Phi^R(x) = \\mathcal{F}_{wlc}(x) + \\frac{1}{2}\\kappa(x-R)^2$ with respect to $x$ for each $R$."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def solve_wlc(R_vals, A, L, kbt, kap):\n",
                "    phi_list = []\n",
                "    \n",
                "    # Helmholtz Free Energy Function\n",
                "    def helmholtz_wlc(x):\n",
                "        u = x / L\n",
                "        # Singularity check\n",
                "        if u >= 1.0:\n",
                "            return 1e9 # Infinity\n",
                "        if u < 0:\n",
                "             # Technically not defined, return high energy to force positive\n",
                "             return 1e9\n",
                "        \n",
                "        term = (1.0/(4*(1-u))) - (u/4) + (u**2/2) - 0.25\n",
                "        return (kbt * L / A) * term\n",
                "\n",
                "    for R in R_vals:\n",
                "        # Objective to minimize\n",
                "        def objective(x):\n",
                "            return helmholtz_wlc(x) + 0.5 * kap * (x - R)**2\n",
                "        \n",
                "        # Bound optimization: x must be in [0, L)\n",
                "        # Use minimize_scalar with bounds\n",
                "        res = minimize_scalar(objective, bounds=(0, L*0.999), method='bounded')\n",
                "        \n",
                "        if res.success:\n",
                "            phi_list.append(res.fun)\n",
                "        else:\n",
                "            phi_list.append(np.nan)\n",
                "            \n",
                "    return np.array(phi_list)\n",
                "\n",
                "phi_poly = solve_wlc(R_values, A_poly, L_poly, kBT, kappa)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Results Plot\n",
                "Plotting $\\Phi(R)$ for both systems."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(10, 6))\n",
                "plt.plot(R_values, phi_rod, label=f'Rigid Rod (b={b_rod} nm)', color='blue', linewidth=2)\n",
                "plt.plot(R_values, phi_poly, label=f'WLC Polymer (A={A_poly} nm, L={L_poly} nm)', color='red', linewidth=2)\n",
                "\n",
                "# Add dashed line for pure spring energy (reference, if system was point mass at 0)\n",
                "# E = 0.5 * k * R^2\n",
                "# plt.plot(R_values, 0.5*kappa*R_values**2, '--', color='gray', alpha=0.5, label='Pure Spring (Reference)')\n",
                "\n",
                "plt.xlabel('Trap Position R (nm)')\n",
                "plt.ylabel(r'Equilibrium Free Energy $\\Phi(R)$ (pN nm)')\n",
                "plt.title(f'Spring-Dependent Conformational Free Energy ($\\\\kappa={kappa}$ pN/nm)')\n",
                "plt.legend()\n",
                "plt.grid(True, alpha=0.3)\n",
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

with open("spring_energy_analysis.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("Notebook 'spring_energy_analysis.ipynb' has been generated.")
