# QHO PINN Teaching Example

This repository contains the companion code for the article **"A Pedagogical Introduction to PINNs in Quantum Mechanics"**.

The example solves the one-dimensional quantum harmonic oscillator using a beginner-friendly physics-informed neural network (PINN) written in PyTorch. The code trains neural-network wavefunctions for the ground state, first excited state, and second excited state using the variational energy, normalization, boundary behavior, parity, and orthogonality constraints.

## Contents

- `src/qho_pinn_three_states.py`: complete Python script used in the article
- `figures/sho_pinn_k_three_states.png`: normalized PINN wavefunctions compared with exact solutions
- `figures/sho_pinn_k_three_states_in_well.png`: wavefunctions displayed inside the harmonic oscillator potential
- `requirements.txt`: minimal Python package requirements
- `CITATION.cff`: citation metadata for the repository

## Installation

Create a Python environment and install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Code

From the repository root, run:

```bash
python src/qho_pinn_three_states.py
```

The script prints the learned energy eigenvalues and writes the generated figures to the working directory.

## Expected Output

For \(k=1\), the first three harmonic oscillator energies should be close to:

- \(E_0 = 0.5\)
- \(E_1 = 1.5\)
- \(E_2 = 2.5\)

Small differences are expected because the PINN is trained numerically on a finite grid with a finite number of optimization steps.

## Citation

If you use this teaching example, please cite the associated article and this repository. The repository metadata are provided in `CITATION.cff`.
