# anyon-qubit-ed

Python package for exact diagonalization of the anyon-Hubbard model in the hard core limit, with Qiskit circuit mapping for quantum simulation.

## Setup

```bash
pip install -e ".[all]"
```

This installs the package with numpy, scipy, matplotlib, qiskit, and pytest.

## Tests

```bash
python -m pytest
```

## Figures

The analysis scripts generate figures to the `figures/` directory.

```bash
python scripts/hofstadter_butterfly.py
python scripts/phase_diagram.py
python scripts/circuit_comparison.py
```

The circuit comparison script requires qiskit.
