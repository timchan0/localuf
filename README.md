# localuf (Local Union-Find)

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://timchan0.github.io/localuf/)

A Python package to simulate and visualise
Union-Find-related decoders for the surface and repetition codes.
Used in the papers on [Snowflake](https://arxiv.org/abs/2406.01701)
and [Macar/Actis](https://quantum-journal.org/papers/q-2023-11-14-1183/).

## Installation Instructions
localuf is available as a [PyPI package](https://pypi.org/project/localuf/)
so it can be installed by running `pip install localuf`.

### Stim circuit-level noise for the surface code

For the surface code with Batch, Global Batch, Forward, or Frugal decoding,
localuf derives the decoding graph and edge probabilities from a Stim detector
error model by default. Install the pinned LightStim source to use this backend.

```sh
pip install 'lightstim @ git+https://github.com/QuTone/LightStim.git@c44e622c00e638474eb95d327d202b49d0a75d5f'
```

```python
from localuf import Surface
from localuf.decoders import MWPM

code = Surface(3, 'circuit-level', scheme='batch')  # Also works with scheme='forward'.
decoder = MWPM(code)
decoder.set_noise_level(0.001)
failures, slenderness = code.SCHEME.run(decoder, noise_level=0.001, n=10)
```

The model uses only Z detectors. By default, each steady-state round has four
CNOT layers and a fused measurement/reset step with an ideal reset.
`demolition=True` separates ancilla measurement and reset into two steps and
gives each an independent error at the parametrization's measurement rate.
`monolingual=True` uses Z-basis measurement and reset for every ancilla and
adds two Hadamard layers on the X ancillas. Demolition alone gives six steps
per round, monolingual operation alone gives seven, and both together give eight.

Batch and Global Batch use a finite Z-memory circuit with `window_height - 1`
syndrome rounds. Destructive data readout provides the final detector layer.
Forward and Frugal tile a steady-state layer from the interior of the detector
error model and sample new faults only in the freshly discovered region.
Use `scheme='frugal'` with `Snowflake`.
Stim-backed Frugal runs batch these fault draws with NumPy independently of
Python's `random.seed()`.

Pass `rotated=True` to select the rotated layout at odd distances of at least 3.
The rotated circuit uses LightStim's perpendicular CNOT schedule. Each detector
adjacent to a spatial boundary has its own boundary node on that side.

```python
from localuf import Surface
from localuf.decoders import Snowflake

code = Surface(5, 'circuit-level', scheme='frugal', rotated=True)
decoder = Snowflake(code)
failures, slenderness = code.SCHEME.run(decoder, noise_level=0.001, n=10)
```

Snowflake supports `method='full'`, `method='sheets'` (sheet early stopping), and
`method='sparse'` (sparse tracking). Pass `method` to `Snowflake` or to
`monte_carlo` as a decoder keyword. Both optimised methods support the 1:1 and
2:1 schedules and require lazy unrooting. Snowflake defaults to `'sparse'`
with lazy unrooting, at least two sheets, and no nodes below the floor.
The sparse decoder stores edge growth and corrections in a circular buffer of sheets.
Other configurations and diagnostic runs use the full window by default.

The rotated layout uses the Stim backend.
Use `scheme='forward'` with `Macar` or `UF` for overlapping-window decoding of the rotated code.
Simulation helpers that accept a `code_class` can also take a factory such as
`functools.partial(Surface, rotated=True)`. For `monte_carlo`, row `m` reports
logical failures and row `n` reports slenderness for time-dependent noise. In
the Frugal scheme this includes warm-up and the final noisy cycles.

Use `circuit_level_backend='legacy'` on `Surface` or the simulation helpers to
reproduce the previous unrotated model without installing LightStim or to run circuit-level
subset sampling. Unmerged redundant boundary edges use the legacy backend.

The legacy backend preserves a known overcount in the published model.
At a non-corner west boundary, the fourth CNOT is absent and the data qubit
idles in its place. The `E westmost` multiplicity already includes that idle.
Merging the diagonal `EU edge` into `E westmost` counts the same idle again.
The correct `EU edge` multiplicity for this case is `(3, 0, 0, 0)`.
The legacy model retains `(3, 0, 1, 0)` to reproduce the published results.

## Snowflake speedup since publication

Snowflake's 2:1 schedule now skips half growth and half merging when no node
is eligible to half-grow after whole merging. This avoids an idle phase while
preserving the correction for the same syndrome stream. This optimisation
postdates the published numerical results. [Snowflake paper](https://quantum-journal.org/papers/q-2026-03-20-2033/)

Pass `skip_idle_half=False` to `Snowflake` to use the original phase sequence
for timing comparisons and visualisations.

## Tutorial
See the [`demo_notebooks/intro.ipynb`](https://github.com/timchan0/localuf/blob/main/demo_notebooks/intro.ipynb)
notebook.
The first section is a demo of the Macar and Actis decoders.
The second section is a demo of the Snowflake decoder.

## Documentation
If you just want to read the documentation,
click the blue **Documentation** badge at the top of this README.

Optionally, you can build the HTML docs locally.
Install Sphinx in your Python environment and ensure Graphviz's `dot` command is on your `PATH`.

- One-liner: `sphinx-build -b html docs docs/_build/html`
- Or via Makefile: `make -C docs html`

## Code Structure
The [class structure page](https://timchan0.github.io/localuf/class_structure.html)
shows inheritance diagrams generated from the source code on each docs build.
