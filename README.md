# localuf (Local Union-Find)

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://timchan0.github.io/localuf/)

A Python package to simulate and visualise
Union-Find-related decoders for the surface and repetition codes.
Used in the papers on [Snowflake](https://arxiv.org/abs/2406.01701)
and [Macar/Actis](https://quantum-journal.org/papers/q-2023-11-14-1183/).

## Installation Instructions
localuf is available as a [PyPI package](https://pypi.org/project/localuf/)
so it can be installed by running `pip install localuf`.

### Snowflake with circuit-level noise

For the unrotated surface code with the Frugal scheme, localuf
derives the decoding window and edge probabilities from a Stim detector error
model. Install the pinned LightStim source to use this backend.

```sh
pip install 'lightstim @ git+https://github.com/QuTone/LightStim.git@c44e622c00e638474eb95d327d202b49d0a75d5f'
```

```python
from localuf import Surface
from localuf.decoders import Snowflake

code = Surface(3, 'circuit-level', scheme='frugal')
failures, slenderness = code.SCHEME.run(Snowflake(code), noise_level=0.001, n=10)
```

The model uses only Z detectors. By default, each steady-state round has four
CNOT layers and a fused measurement/reset step with an ideal reset.
`demolition=True` separates ancilla measurement and reset into two steps and
gives each an independent error at the parametrization's measurement rate.
`monolingual=True` uses Z-basis measurement and reset for every ancilla and
adds two Hadamard layers on the X ancillas. Demolition alone gives six steps
per round, monolingual operation alone gives seven, and both together give eight.

Frugal samples edges from the interior of the detector error model and retains
its usual warm-up, final cycle, and cleanup. Use `circuit_level_backend='legacy'`
on `Surface` or on the Monte Carlo, Frugal runtime, and Frugal latency helpers
to reproduce the previous model without installing LightStim. Unmerged boundary
edges require the legacy backend.

The legacy backend preserves a known overcount in the published model.
At a non-corner west boundary, the fourth CNOT is absent and the data qubit
idles in its place. The `E westmost` multiplicity already includes that idle.
Merging the diagonal `EU edge` into `E westmost` counts the same idle again.
The correct `EU edge` multiplicity for this case is `(3, 0, 0, 0)`.
The legacy model retains `(3, 0, 1, 0)` to reproduce the published results.

## Tutorial
See the [`demo_notebooks/intro.ipynb`](https://github.com/timchan0/localuf/blob/main/demo_notebooks/intro.ipynb)
notebook.
The first section is a demo of the Macar and Actis decoders.
The second section is a demo of the Snowflake decoder.

## Documentation
If you just want to read the documentation,
click the blue **Documentation** badge at the top of this README.

Optionally, you can build the HTML docs locally.
First ensure you are in a Python environment (conda env, venv, etc.) where Sphinx is installed:

- One-liner: `sphinx-build -b html docs docs/_build/html`
- Or via Makefile: `make -C docs html`

## Code Structure
All UML class diagrams can be found in [`uml_class_diagrams.md`](https://github.com/timchan0/localuf/blob/main/uml_class_diagrams.md).
