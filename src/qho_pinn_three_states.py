"""
Extension of the earlier PINN problem.

Potential:
    V(x) = 0.5 * k * x^2

Goal:
    Find the energy eigenvalues and eigenfunctions for
    1. ground state
    2. first excited state
    3. second excited state

This file does not replace the earlier single-state code. It is a separate
extension script.

The code uses a beginner-friendly variational PINN idea:
    energy = <psi|H|psi> / <psi|psi>

The neural network learns psi(x). The loss is built from the physics energy,
boundary conditions, parity, normalization, and orthogonality.
"""

import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-pinn")

try:
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn as nn
except ModuleNotFoundError as error:
    missing_package = error.name
    raise SystemExit(
        f"Missing Python package: {missing_package}\n"
        "Install the required packages with:\n"
        "    pip install -r requirements.txt"
    ) from error


# -----------------------------
# 1. Basic setup
# -----------------------------

torch.manual_seed(7)
np.random.seed(7)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

# Change k to study a different oscillator strength.
k = 1.0
omega = math.sqrt(k)

# We use hbar = 1 and mass = 1.
# For V(x) = 0.5 * k * x^2, omega = sqrt(k).
# Exact energies are E_n = (n + 0.5) * omega.
x_min = -5.0 / math.sqrt(omega)
x_max = 5.0 / math.sqrt(omega)
n_points = 201

x = torch.linspace(x_min, x_max, n_points, device=device).view(-1, 1)
x_boundary = torch.tensor([[x_min], [x_max]], dtype=torch.float32, device=device)


# -----------------------------
# 2. Model and physics helpers
# -----------------------------

def make_model():
    """Small neural network: input x, output psi(x)."""
    model = nn.Sequential(
        nn.Linear(1, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    )

    return model.to(device)


def exact_energy(n):
    """Exact energy eigenvalue."""
    return (n + 0.5) * omega


def exact_wavefunction(n, x_values):
    """Exact normalized wavefunctions for n = 0, 1, and 2."""
    alpha = omega
    y = np.sqrt(alpha) * x_values

    if n == 0:
        hermite = np.ones_like(y)
    elif n == 1:
        hermite = 2.0 * y
    elif n == 2:
        hermite = 4.0 * y**2 - 2.0
    else:
        raise ValueError("This script only handles n = 0, 1, 2.")

    normalization = (alpha / math.pi) ** 0.25
    normalization /= math.sqrt((2.0**n) * math.factorial(n))

    return normalization * hermite * np.exp(-0.5 * alpha * x_values**2)


def energy_expectation(model, x_train):
    """
    Calculate <psi|H|psi> / <psi|psi>.

    H = -0.5 d^2/dx^2 + V(x)

    After integration by parts, the kinetic energy can be written as
    0.5 * integral (dpsi/dx)^2 dx. This only needs the first derivative.
    """
    x_train = x_train.clone().detach().requires_grad_(True)
    x_flat = x_train.squeeze()

    psi = model(x_train).squeeze()

    dpsi_dx = torch.autograd.grad(
        psi,
        x_train,
        grad_outputs=torch.ones_like(psi),
        create_graph=True,
    )[0].squeeze()

    potential = 0.5 * k * x_flat**2

    norm = torch.trapz(psi**2, x_flat)
    kinetic_energy = torch.trapz(0.5 * dpsi_dx**2, x_flat)
    potential_energy = torch.trapz(potential * psi**2, x_flat)

    energy = (kinetic_energy + potential_energy) / (norm + 1e-8)

    return energy, norm, psi, x_flat


def boundary_loss(model):
    """The wavefunction should be close to zero at x_min and x_max."""
    psi_boundary = model(x_boundary)
    return torch.mean(psi_boundary**2)


def parity_loss(model, x_train, state_number):
    """
    Quantum harmonic oscillator states have parity:
        n = 0, 2 are even: psi(x) = psi(-x)
        n = 1 is odd:     psi(x) = -psi(-x)
    """
    psi_x = model(x_train)
    psi_minus_x = model(-x_train)

    if state_number % 2 == 0:
        return torch.mean((psi_x - psi_minus_x) ** 2)

    return torch.mean((psi_x + psi_minus_x) ** 2)


def orthogonality_loss(psi, norm, x_flat, previous_wavefunctions):
    """
    Different eigenfunctions should be orthogonal:
        integral psi_i(x) psi_j(x) dx = 0
    """
    if len(previous_wavefunctions) == 0:
        return torch.tensor(0.0, device=device)

    psi_normalized = psi / torch.sqrt(norm + 1e-8)
    loss = torch.tensor(0.0, device=device)

    for old_psi in previous_wavefunctions:
        overlap = torch.trapz(psi_normalized * old_psi, x_flat)
        loss = loss + overlap**2

    return loss


def normalized_wavefunction_on_grid(model):
    """Return normalized psi(x) values on the training grid."""
    with torch.no_grad():
        psi = model(x).squeeze()
        x_flat = x.squeeze()
        norm = torch.trapz(psi**2, x_flat)
        psi = psi / torch.sqrt(norm + 1e-8)

    return psi.detach()


# -----------------------------
# 3. Train one state at a time
# -----------------------------

def train_one_state(state_number, previous_wavefunctions):
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    n_epochs = 3000

    print(f"\nTraining state n = {state_number}", flush=True)

    for epoch in range(1, n_epochs + 1):
        optimizer.zero_grad()

        energy, norm, psi, x_flat = energy_expectation(model, x)

        loss_energy = energy
        loss_boundary = boundary_loss(model)
        loss_norm = (norm - 1.0) ** 2
        loss_parity = parity_loss(model, x, state_number)
        loss_orthogonal = orthogonality_loss(
            psi,
            norm,
            x_flat,
            previous_wavefunctions,
        )

        loss = (
            loss_energy
            + 10.0 * loss_boundary
            + 2.0 * loss_norm
            + 2.0 * loss_parity
            + 50.0 * loss_orthogonal
        )

        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 300 == 0:
            print(
                f"Epoch {epoch:4d} | "
                f"E_{state_number} = {energy.item():.6f} | "
                f"exact = {exact_energy(state_number):.6f}",
                flush=True,
            )

    return model


models = []
previous_wavefunctions = []

for n in range(3):
    trained_model = train_one_state(n, previous_wavefunctions)
    models.append(trained_model)
    previous_wavefunctions.append(normalized_wavefunction_on_grid(trained_model))


# -----------------------------
# 4. Print energy eigenvalues
# -----------------------------

print("\nEnergy eigenvalues", flush=True)

learned_energies = []

for n in range(3):
    energy, _, _, _ = energy_expectation(models[n], x)
    learned_energies.append(energy.item())

    print(
        f"n = {n}: "
        f"PINN E = {energy.item():.6f}, "
        f"exact E = {exact_energy(n):.6f}, "
        f"absolute error = {abs(energy.item() - exact_energy(n)):.6f}",
        flush=True,
    )


# -----------------------------
# 5. Plot eigenfunctions
# -----------------------------

x_plot = np.linspace(x_min, x_max, 600).reshape(-1, 1)
x_plot_tensor = torch.tensor(x_plot, dtype=torch.float32, device=device)
x_plot_flat = x_plot.ravel()

state_colors = ["#2563EB", "#E11D48", "#16A34A"]
panel_colors = ["#EFF6FF", "#FFF1F2", "#ECFDF5"]
exact_color = "#111827"

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
fig.patch.set_facecolor("#FFFBF7")

normalized_pinn_wavefunctions = []
exact_wavefunctions = []

for n in range(3):
    with torch.no_grad():
        psi_pinn = models[n](x_plot_tensor).cpu().numpy().ravel()

    psi_exact = exact_wavefunction(n, x_plot_flat)

    # Normalize the PINN result before plotting.
    norm_plot = np.trapezoid(psi_pinn**2, x_plot_flat)
    psi_pinn = psi_pinn / np.sqrt(norm_plot + 1e-8)

    # The overall sign of a wavefunction is arbitrary.
    if np.sum(psi_pinn * psi_exact) < 0:
        psi_pinn = -psi_pinn

    normalized_pinn_wavefunctions.append(psi_pinn)
    exact_wavefunctions.append(psi_exact)

    axes[n].set_facecolor(panel_colors[n])
    axes[n].plot(
        x_plot_flat,
        psi_pinn,
        color=state_colors[n],
        label=f"PINN psi_{n}(x)",
        linewidth=3.0,
    )
    axes[n].plot(
        x_plot_flat,
        psi_exact,
        "--",
        color=exact_color,
        label=f"Exact psi_{n}(x)",
        linewidth=2.0,
    )
    axes[n].axhline(0.0, color="#64748B", linewidth=0.9, alpha=0.7)
    axes[n].set_ylabel(f"psi_{n}(x)", color=state_colors[n], fontweight="bold")
    axes[n].grid(True, color="#CBD5E1", linewidth=0.8, alpha=0.8)
    axes[n].legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=state_colors[n],
    )

    for spine in axes[n].spines.values():
        spine.set_color(state_colors[n])
        spine.set_linewidth(1.2)

axes[-1].set_xlabel("x")
fig.suptitle(
    f"Normalized Eigenfunctions for V(x) = 0.5 * {k} * x^2",
    fontsize=15,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig("sho_pinn_k_three_states.png", dpi=150)
print("\nSaved plot to: sho_pinn_k_three_states.png", flush=True)


# -----------------------------
# 6. Plot normalized wavefunctions in the potential well
# -----------------------------

potential_plot = 0.5 * k * x_plot_flat**2
wavefunction_scale = 0.45 * omega

plt.figure(figsize=(9, 6))
plt.plot(
    x_plot_flat,
    potential_plot,
    color="black",
    linewidth=2,
    label="V(x)",
)

for n in range(3):
    energy_level = learned_energies[n]
    psi_pinn = normalized_pinn_wavefunctions[n]
    psi_exact = exact_wavefunctions[n]

    shifted_pinn = energy_level + wavefunction_scale * psi_pinn
    shifted_exact = exact_energy(n) + wavefunction_scale * psi_exact

    plt.axhline(
        energy_level,
        color=f"C{n}",
        linestyle=":",
        linewidth=1.5,
    )
    plt.plot(
        x_plot_flat,
        shifted_pinn,
        color=f"C{n}",
        linewidth=2,
        label=f"normalized PINN psi_{n}(x) at E_{n}",
    )
    plt.plot(
        x_plot_flat,
        shifted_exact,
        color=f"C{n}",
        linestyle="--",
        linewidth=1.2,
        alpha=0.8,
        label=f"exact psi_{n}(x)",
    )

    plt.text(
        x_max * 0.78,
        energy_level + 0.04 * omega,
        f"E_{n} = {energy_level:.3f}",
        color=f"C{n}",
    )

plt.xlabel("x")
plt.ylabel("energy")
plt.title(f"Normalized Eigenfunctions in V(x) = 0.5 * {k} * x^2")
plt.ylim(0.0, exact_energy(2) + 0.9 * omega)
plt.grid(True, alpha=0.3)
plt.legend(loc="upper center", ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig("sho_pinn_k_three_states_in_well.png", dpi=150)
print("Saved plot to: sho_pinn_k_three_states_in_well.png", flush=True)

if "agg" not in plt.get_backend().lower():
    plt.show()
