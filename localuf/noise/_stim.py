"""Stim circuit-level noise for the unrotated surface code with Frugal."""

from collections.abc import Iterable
from itertools import chain, cycle
from math import inf, isclose
import random

import stim

from localuf.noise.main import CircuitLevel, Noise
from localuf.type_aliases import Edge, Node, Parametrization


_ROUNDS = 5
_PROBE_NOISE_LEVEL = 1e-3
# Both stabilizer types use these offsets in LightStim's patch coordinates.
_CNOT_OFFSETS = ((0, -1), (1, 0), (-1, 0), (0, 1))
_MEASURE_RESETS = {'M': ('R', 'MR'), 'MX': ('RX', 'MRX')}
# Displacements in the orientation used by Snowflake's surface-code pointers.
_EDGE_OFFSETS = {(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, -1), (0, 1, 1), (1, 1, 1)}


def _build_memory_circuit(d: int, *, demolition: bool = False, monolingual: bool = False) -> stim.Circuit:
    """Build a clean Z-memory experiment with graph coordinates on all detectors."""
    try:
        from lightstim.ir.builder import CircuitBuilder
        from lightstim.ir.qec_system import QECSystem
        from lightstim.ir.tracker import SyndromeTracker
        from lightstim.qec_code.surface_code.unrotated import UnrotatedSurfaceCode
    except ModuleNotFoundError as exc:
        if exc.name != 'lightstim':
            raise
        raise ImportError(
            'The Stim backend requires LightStim. See the localuf installation instructions '
            "or select circuit_level_backend='legacy'."
        ) from exc

    system = QECSystem()
    system.add_patch(UnrotatedSurfaceCode(distance=d), name='memory')
    x_stabilizers = system.active_stabilizers_x
    z_stabilizers = system.active_stabilizers_z
    x_ancillas = sorted(system.active_syndrome_indices_x)
    z_ancillas = sorted(system.active_syndrome_indices_z)
    ancillas = x_ancillas + z_ancillas  # Preserve the X-then-Z measurement record order.

    extraction = stim.Circuit()
    if monolingual:
        extraction.append('R', ancillas)
        extraction.append('TICK')
        extraction.append('H', x_ancillas)
    else:
        extraction.append('RX', x_ancillas)
        extraction.append('R', z_ancillas)
    extraction.append('TICK')
    for dx, dy in _CNOT_OFFSETS:
        targets = []
        for stabilizers, ancilla_is_control in ((x_stabilizers, True), (z_stabilizers, False)):
            for stabilizer in stabilizers:
                x, y = stabilizer['syn_coord']
                ancilla = stabilizer['syn_idx']
                data = system.index_map.get((x + dx, y + dy))
                if data in stabilizer['data_indices']:
                    targets.extend((ancilla, data) if ancilla_is_control else (data, ancilla))
        extraction.append('CX', targets)
        extraction.append('TICK')
    if monolingual:
        extraction.append('H', x_ancillas)
        extraction.append('TICK')
        extraction.append('M', ancillas)
    else:
        extraction.append('MX', x_ancillas)
        extraction.append('M', z_ancillas)

    tracker = SyndromeTracker(system.num_qubits, expected_num_logicals=system.num_logicals)
    builder = CircuitBuilder(tracker, system)
    data_bases = dict.fromkeys(sorted(system.data_indices), 'Z')
    builder.write_coordinates()
    # In demolition mode the noise injector adds faults to the ancilla resets.
    builder.initialize(data_bases, n=system.num_qubits, noiseless=demolition)
    builder.circuit.append('TICK')
    builder.apply_syndrome_extraction(extraction, rounds=_ROUNDS, z_only=True)
    builder.apply_data_readout(data_bases, z_only=True)
    coords = [stabilizer['syn_coord'] for stabilizer in z_stabilizers]
    return _finish_memory_circuit(
        builder.to_stim_circuit(), coords, demolition=demolition, monolingual=monolingual,
    )


def _finish_memory_circuit(
    circuit: stim.Circuit,
    final_coords: Iterable[tuple[int, int]],
    *,
    demolition: bool,
    monolingual: bool,
) -> stim.Circuit:
    """Assign final detector coordinates and fuse non-demolition readout and reset moments."""
    moments: list[list[stim.CircuitInstruction]] = [[]]
    for instruction in circuit.flattened():
        if instruction.name == 'TICK':
            moments.append([])
        else:
            moments[-1].append(instruction)

    if not demolition:
        fused = 0
        for readout, following in zip(moments, moments[1:]):
            for k, instruction in enumerate(readout):
                if instruction.name not in _MEASURE_RESETS:
                    continue
                reset_name, fused_name = _MEASURE_RESETS[instruction.name]
                targets = instruction.targets_copy()
                reset = next((gate for gate in following if gate.name == reset_name), None)
                if reset is not None and reset.targets_copy() == targets:
                    readout[k] = stim.CircuitInstruction(fused_name, targets)
                    following.remove(reset)
                    fused += 1
        readouts_per_round = 1 if monolingual else 2
        if fused != readouts_per_round * (_ROUNDS - 1):
            raise ValueError('Unexpected LightStim readout/reset layout in the surface-code circuit.')

    result = stim.Circuit()
    coords = iter(final_coords)
    for moment in filter(None, moments):
        if result:
            result.append('TICK')
        for instruction in moment:
            if instruction.name == 'DETECTOR' and not instruction.gate_args_copy():
                coord = next(coords, None)
                if coord is None:
                    raise ValueError('Unexpected coordinate-free detector in the LightStim circuit.')
                result.append('DETECTOR', instruction.targets_copy(), (*coord, _ROUNDS + 1))
            else:
                result.append(instruction)
    if next(coords, None) is not None:
        raise ValueError('Missing final Z detectors in the LightStim circuit.')
    return result


def _noisy_memory_circuit(
    clean: stim.Circuit,
    parametrization: Parametrization,
    noise_level: float,
    *,
    demolition: bool = False,
) -> stim.Circuit:
    """Apply the same physical rates as the legacy parametrization."""
    from lightstim.noise.config import NoiseConfig
    from lightstim.noise.injector import NoiseInjector

    _, _, idle_flip, readout_flip = CircuitLevel._ALL_COEFFICIENTS[parametrization]
    p_1q = 1.5 * idle_flip * noise_level  # Two of the three Pauli errors flip a given basis.
    p_meas = readout_flip * noise_level
    config = NoiseConfig(
        p_1q=p_1q,
        p_2q=noise_level,
        p_idle=p_1q,
        p_meas=p_meas,
        p_reset=p_meas if demolition else 0.0,
    )
    injector = NoiseInjector.from_circuit_level_with_idling(config, list(range(clean.num_qubits)))
    return injector.inject_noise(clean)


def _shift_edge(edge: Edge, delta_t: int) -> Edge:
    u, v = edge
    return (*u[:-1], u[-1] + delta_t), (*v[:-1], v[-1] + delta_t)


def _graphlike_edge(nodes: list[Node], logical_flip: bool, d: int) -> Edge:
    if len(nodes) == 1:
        i, j, t = nodes[0]
        # At d=2 the detector is adjacent to both boundaries. L0 crosses the west edge.
        boundary = -1 if logical_flip else d - 1
        if j != (0 if logical_flip else d - 2):
            raise ValueError(f'Unexpected boundary mechanism at {nodes[0]} with {logical_flip=}.')
        nodes.append((i, boundary, t))
    elif len(nodes) != 2 or logical_flip:
        raise ValueError(f'Unsupported Stim error mechanism with {nodes=} and {logical_flip=}.')

    u, v = sorted(nodes)
    if tuple(b - a for a, b in zip(u, v)) not in _EDGE_OFFSETS:
        raise ValueError(f'Stim edge {(u, v)} is incompatible with Snowflake neighbours.')
    return u, v


def _steady_edge_probabilities(dem: stim.DetectorErrorModel, d: int) -> dict[Edge, float]:
    """Get one bulk layer of edges, anchored by their earliest endpoint."""
    dem = dem.flattened()
    coords = dem.get_detector_coordinates()
    expected_coords = {
        (2*i, 2*j + 1, t) for t in range(1, _ROUNDS + 2) for i in range(d) for j in range(d - 1)
    }
    if (dem.num_observables != 1 or len(coords) != len(expected_coords)
            or {tuple(coord) for coord in coords.values()} != expected_coords):
        raise ValueError('Unexpected detector coordinates or observable count for Stim Z memory.')
    detectors = {k: (int(x)//2, int(y)//2, int(t)) for k, (x, y, t) in coords.items()}

    # The first syndrome sheet is at t=1 and the final data-readout sheet at t=6.
    layers: dict[int, dict[Edge, float]] = {2: {}, 3: {}}
    for instruction in dem:
        if instruction.type != 'error':
            continue
        targets = instruction.targets_copy()
        if any(target.is_separator() for target in targets):
            raise ValueError(f'Unsupported decomposed Stim error mechanism {instruction}.')
        nodes = [detectors[target.val] for target in targets if target.is_relative_detector_id()]
        logical_flip = any(target.is_logical_observable_id() for target in targets)
        if not nodes and not logical_flip:
            continue
        edge = _graphlike_edge(nodes, logical_flip, d)
        t = min(node[-1] for node in edge)
        if t in layers:
            edge = _shift_edge(edge, -t)
            probability, = instruction.args_copy()
            previous = layers[t].get(edge, 0.0)
            layers[t][edge] = probability + previous - 2 * probability * previous

    first, second = layers.values()
    if first.keys() != second.keys() or any(
        not isclose(p, second[edge], rel_tol=1e-12) for edge, p in first.items()
    ):
        raise ValueError('Adjacent interior layers of the Stim graph disagree.')
    return second


class StimCircuitLevel(Noise):
    """Sample graphlike Stim error mechanisms in the fresh region of a Frugal window."""

    def __init__(
        self,
        d: int,
        window_height: int,
        parametrization: Parametrization,
        *,
        demolition: bool = False,
        monolingual: bool = False,
    ):
        if d < 2 or window_height < 2:
            raise ValueError('The Stim backend requires distance and window height of at least 2.')
        self._distance = d
        self._parametrization = parametrization
        self._demolition = demolition
        self._clean_circuit = _build_memory_circuit(d, demolition=demolition, monolingual=monolingual)
        probe_probabilities = self._dem_probabilities(_PROBE_NOISE_LEVEL)
        self.commit_edges = tuple(sorted(probe_probabilities))
        window_layers = tuple(
            tuple(_shift_edge(edge, t) for edge in self.commit_edges) for t in range(window_height)
        )
        self.window_edges = tuple(chain.from_iterable(window_layers))
        self._fresh_edges = window_layers[-1]
        self._probability_cache = {_PROBE_NOISE_LEVEL: probe_probabilities}
        self._weight_cache: dict[float | None, dict[Edge, tuple[float, float]]] = {}

    def __str__(self) -> str:
        return 'circuit-level'

    def _dem_probabilities(self, noise_level: float) -> dict[Edge, float]:
        noisy_circuit = _noisy_memory_circuit(
            self._clean_circuit, self._parametrization, noise_level, demolition=self._demolition,
        )
        return _steady_edge_probabilities(noisy_circuit.detector_error_model(), self._distance)

    def _edge_probabilities(self, noise_level: float) -> dict[Edge, float]:
        if not 0 <= noise_level <= 1:
            raise ValueError('The noise level must be in [0, 1].')
        if noise_level not in self._probability_cache:
            probabilities = self._dem_probabilities(noise_level)
            if not probabilities.keys() <= self._probability_cache[_PROBE_NOISE_LEVEL].keys():
                raise ValueError('Stim produced an edge outside the circuit-level window.')
            self._probability_cache[noise_level] = probabilities
        return self._probability_cache[noise_level]

    def make_error(self, noise_level: float) -> set[Edge]:
        if noise_level == 0:
            return set()
        probabilities = self._edge_probabilities(noise_level)
        return {
            fresh for fresh, base in zip(self._fresh_edges, self.commit_edges, strict=True)
            if random.random() < probabilities.get(base, 0.0)
        }

    def get_edge_weights(self, noise_level: float | None) -> dict[Edge, tuple[float, float]]:
        if noise_level not in self._weight_cache:
            if noise_level in (None, 0):
                weights = dict.fromkeys(self.window_edges, (0.0, 1.0))
            else:
                probabilities = self._edge_probabilities(noise_level)
                sheet_weights = []
                for base in self.commit_edges:
                    p = probabilities.get(base, 0.0)
                    weight = inf if p == 0 else -inf if p == 1 else self.log_odds_of_no_flip(p)
                    sheet_weights.append((p, weight))
                weights = dict(zip(self.window_edges, cycle(sheet_weights)))
            self._weight_cache[noise_level] = weights
        return self._weight_cache[noise_level]

    @property
    def ALL_WEIGHTS(self) -> Iterable[int]:
        raise NotImplementedError('Subset sampling is unavailable for the Stim Frugal backend.')

    @property
    def ALL_WEIGHTS_INDEX(self):
        raise NotImplementedError('Subset sampling is unavailable for the Stim Frugal backend.')

    def force_error(self, weight: int | tuple[int, ...]) -> set[Edge]:
        raise NotImplementedError('Subset sampling is unavailable for the Stim Frugal backend.')

    def subset_probability(self, weights, noise_level: float) -> Iterable[float]:
        raise NotImplementedError('Subset sampling is unavailable for the Stim Frugal backend.')
