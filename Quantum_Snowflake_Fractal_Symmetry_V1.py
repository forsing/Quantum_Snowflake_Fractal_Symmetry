# Quantum_Snowflake_Fractal_Symmetry 



# =============================================================================
# Quantum_Snowflake_Fractal_Symmetry_V1.py
# =============================================================================
#
# Quantum Snowflake Fractal Symmetry V1
#
# C6 Cyclic Symmetry
# Six-Arm Temporal Geometry
# Four-Level Fractal Self-Similarity
# Quantum Spectral Dispersion
# Coherent Scale Interference
# Quantum Predictive Memory
# Collective Rotational Sectors
# Exact Joint Normalization
# Exact Constrained Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV FILES
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_ARMS = 6
N_SCALES = 4

SCALES = (1, 3, 9, 27)

WINDOWS = (6, 18, 54, 162)

ARM_QUBITS = 3
SCALE_QUBITS = 2
TOTAL_QUBITS = 5

HILBERT_DIM = 2 ** TOTAL_QUBITS

ARM_REGISTER_DIM = 2 ** ARM_QUBITS

ACTIVE_DIM = N_ARMS * N_SCALES

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 240

BATCH_SIZE = 256

DETAILS = False

EPS = 1.0e-14

TWO_PI = 2.0 * math.pi


# =============================================================================
# TEMPORAL AND QUANTUM PARAMETERS
# =============================================================================

# Jačina faznog kodiranja istorije.

ENCODING_STRENGTHS = (
    0.75,
    1.50,
    2.50,
)

# Jačina kvantne fazne disperzije.

DISPERSION_STRENGTHS = (
    0.65,
    1.30,
)

# Kalibracija prediktivnog odnosa kvantnih memorija.

MEMORY_POWERS = (
    0.10,
    0.25,
    0.50,
    1.00,
    2.00,
    4.00,
)

# Doprinos kolektivne rotacione geometrije.

SECTOR_COUPLINGS = (
    0.25,
    0.60,
    0.95,
)


# =============================================================================
# C6 GEOMETRY
# =============================================================================

ARM_INDICES = np.arange(
    N_ARMS,
    dtype=np.int64,
)

ARM_ANGLES = (
    TWO_PI * ARM_INDICES / N_ARMS
)

C6_ROOTS = np.exp(
    1j * ARM_ANGLES
)

ACTIVE_INDICES = np.array(
    [
        scale * ARM_REGISTER_DIM + arm
        for scale in range(N_SCALES)
        for arm in range(N_ARMS)
    ],
    dtype=np.int64,
)

INACTIVE_INDICES = np.array(
    [
        scale * ARM_REGISTER_DIM + arm
        for scale in range(N_SCALES)
        for arm in range(
            N_ARMS,
            ARM_REGISTER_DIM,
        )
    ],
    dtype=np.int64,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    encoding: float
    dispersion: float
    memory_power: float
    sector_coupling: float


@dataclass
class QuantumKernel:

    circuit: QuantumCircuit
    operator: np.ndarray
    active_operator: np.ndarray


@dataclass
class QuantumFeatures:

    probabilities: np.ndarray
    arms: np.ndarray


@dataclass
class QuantumMemory:

    hit: np.ndarray
    miss: np.ndarray
    rotational_moment: complex
    transition_count: int


@dataclass
class EvaluationData:

    log_ratios: np.ndarray
    arms: np.ndarray
    previous_sectors: np.ndarray
    target_sectors: np.ndarray
    targets: np.ndarray


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_weights: np.ndarray
    next_arms: np.ndarray
    next_sectors: np.ndarray
    memory_signature: np.ndarray
    history: np.ndarray
    next_log_probability: float
    unconstrained_next: tuple


# =============================================================================
# NUMERICAL CHECKS
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(array, name):

    require(
        np.all(np.isfinite(array)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    require(
        matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1],
        f"{name}: matrica nije kvadratna.",
    )

    size = matrix.shape[0]

    identity = np.eye(
        size,
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti = {error}",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan zapis."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "postoje duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik CSV podataka.",
    )

    return draws


# =============================================================================
# OCCUPATION REPRESENTATION
# =============================================================================

def encode_draws(draws):

    occupation = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.float64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1.0

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Neispravna binarna reprezentacija kombinacija.",
    )

    return occupation


# =============================================================================
# SIX-ARM FRACTAL TEMPORAL GEOMETRY
# =============================================================================
#
# Svaki broj dobija šest vremenskih krakova.
#
# Skala 0:
# 6 krakova po 1 kolo.
#
# Skala 1:
# 6 krakova po 3 kola.
#
# Skala 2:
# 6 krakova po 9 kola.
#
# Skala 3:
# 6 krakova po 27 kola.
#
# Skale su povezane faktorom 3.
#
# Za svaki istorijski trenutak t koriste se samo kola
# sa indeksima manjim ili jednakim t.
#
# Početne nepotpune skale koriste samo dostupne podatke.
#
# =============================================================================

def build_temporal_geometry(occupation):

    n = len(occupation)

    cumulative = np.zeros(
        (n + 1, N_NUMBERS),
        dtype=np.float64,
    )

    cumulative[1:] = np.cumsum(
        occupation,
        axis=0,
    )

    geometry = np.zeros(
        (
            n,
            N_NUMBERS,
            N_SCALES,
            N_ARMS,
        ),
        dtype=np.float64,
    )

    times = np.arange(
        1,
        n + 1,
        dtype=np.int64,
    )

    for scale_index, width in enumerate(SCALES):

        for arm in range(N_ARMS):

            right = np.maximum(
                times - arm * width,
                0,
            )

            left = np.maximum(
                times - (arm + 1) * width,
                0,
            )

            available = right - left

            counts = (
                cumulative[right]
                - cumulative[left]
            )

            # Lokalna razlika u odnosu na prethodno
            # raspoloživu istorijsku osnovu.
            #
            # Osnova se računa bez budućih kola.

            historical_rate = (
                cumulative[times]
                / times[:, None]
            )

            centered = (
                counts
                - available[:, None] * historical_rate
            )

            denominator = np.sqrt(
                np.maximum(
                    available,
                    1,
                )
            )[:, None]

            geometry[
                :,
                :,
                scale_index,
                arm,
            ] = centered / denominator

    check_finite(
        geometry,
        "Fractal temporal geometry",
    )

    return geometry


# =============================================================================
# C6 FOURIER BASIS
# =============================================================================
#
# F6[k,j] = exp(-2*pi*i*k*j/6) / sqrt(6)
#
# Matrica se ugrađuje u trokubitski registar dimenzije 8.
#
# Stanja 6 i 7 ostaju neaktivna.
#
# =============================================================================

def c6_fourier():

    indices = np.arange(
        N_ARMS,
        dtype=np.float64,
    )

    matrix = np.exp(
        -1j
        * TWO_PI
        * np.outer(indices, indices)
        / N_ARMS
    ) / math.sqrt(N_ARMS)

    check_unitary(
        matrix,
        "C6 Fourier",
    )

    return matrix


def embedded_c6_fourier():

    matrix = np.eye(
        ARM_REGISTER_DIM,
        dtype=np.complex128,
    )

    matrix[
        :N_ARMS,
        :N_ARMS,
    ] = c6_fourier()

    check_unitary(
        matrix,
        "Embedded C6 Fourier",
    )

    return matrix


# =============================================================================
# DIRECTIONAL SPECTRAL DISPERSION
# =============================================================================
#
# Simetrični deo:
#
# 2 - 2*cos(2*pi*k/6)
#
# Usmereni deo:
#
# sin(2*pi*k/6)
#
# Usmereni deo razlikuje suprotne smerove cikličnog kretanja.
#
# Različite vremenske skale dobijaju različite fazne pomake.
#
# =============================================================================

def spectral_dispersion(dispersion):

    phases = np.ones(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    symmetric = (
        2.0 - 2.0 * np.cos(ARM_ANGLES)
    )

    directional = np.sin(
        ARM_ANGLES
    )

    for scale in range(N_SCALES):

        scale_factor = 1.0 / math.sqrt(
            scale + 1.0
        )

        direction_factor = (
            (scale + 1.0) / N_SCALES
        )

        spectrum = (
            scale_factor * symmetric
            + direction_factor * directional
        )

        for mode in range(N_ARMS):

            index = (
                scale * ARM_REGISTER_DIM
                + mode
            )

            phases[index] = np.exp(
                -1j
                * dispersion
                * spectrum[mode]
            )

    operator = np.diag(
        phases
    )

    check_unitary(
        operator,
        "Directional spectral dispersion",
    )

    return operator


# =============================================================================
# QISKIT SNOWFLAKE CIRCUIT
# =============================================================================
#
# q0, q1, q2 : šest krakova
# q3, q4     : četiri vremenske skale
#
# 1. C6 Fourier transformacija.
# 2. Kontrolisana usmerena spektralna disperzija.
# 3. Hadamardova interferencija između skala.
# 4. Inverzna C6 transformacija.
# 5. Lokalno fazno povezivanje skala i krakova.
# 6. Završna koherentna interferencija.
#
# =============================================================================

def build_quantum_kernel(dispersion):

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    fourier = embedded_c6_fourier()

    circuit.append(
        UnitaryGate(
            fourier,
            label="C6-F",
        ),
        [0, 1, 2],
    )

    dispersion_matrix = spectral_dispersion(
        dispersion
    )

    circuit.append(
        UnitaryGate(
            dispersion_matrix,
            label="C6-Dispersion",
        ),
        [0, 1, 2, 3, 4],
    )

    circuit.h(3)
    circuit.h(4)

    circuit.append(
        UnitaryGate(
            fourier.conj().T,
            label="C6-Inv",
        ),
        [0, 1, 2],
    )

    # Fazno povezivanje vremenskih nivoa i krakova.

    coupling = np.ones(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    for scale in range(N_SCALES):

        for arm in range(N_ARMS):

            index = (
                scale * ARM_REGISTER_DIM
                + arm
            )

            angle = (
                dispersion
                * (scale + 1)
                * math.sin(
                    ARM_ANGLES[arm]
                    + scale * math.pi / 6.0
                )
                / N_SCALES
            )

            coupling[index] = np.exp(
                1j * angle
            )

    circuit.append(
        UnitaryGate(
            np.diag(coupling),
            label="FractalPhase",
        ),
        [0, 1, 2, 3, 4],
    )

    circuit.h(3)
    circuit.h(4)

    # Qiskit formira stvarni operator prediktivnog kola.
    #
    # Isti operator se primenjuje na sve istorijske ulaze.
    # Vektorizacija smanjuje vreme lokalne simulacije.

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Qiskit Snowflake operator",
    )

    leakage = np.max(
        np.abs(
            operator[
                np.ix_(
                    INACTIVE_INDICES,
                    ACTIVE_INDICES,
                )
            ]
        )
    )

    require(
        leakage < 1.0e-10,
        "Kvantno kolo izlazi iz aktivnog C6 prostora.",
    )

    active_operator = operator[
        np.ix_(
            ACTIVE_INDICES,
            ACTIVE_INDICES,
        )
    ].copy()

    check_unitary(
        active_operator,
        "Active quantum operator",
    )

    return QuantumKernel(
        circuit=circuit,
        operator=operator,
        active_operator=active_operator,
    )


# =============================================================================
# QUANTUM STATE ENCODING
# =============================================================================
#
# Za geometriju x(s,a):
#
# psi(s,a) proporcionalno je
#
# sqrt(1 + x(s,a)^2) * exp(i*alpha*atan(x(s,a)))
#
# Veličina odstupanja utiče na modul amplitude.
# Smer odstupanja utiče na relativnu fazu.
#
# =============================================================================

def encode_quantum_states(
    geometry,
    encoding,
):

    require(
        geometry.shape[-2:]
        == (N_SCALES, N_ARMS),
        "Neispravna geometrija kvantnog ulaza.",
    )

    flat = geometry.reshape(
        -1,
        ACTIVE_DIM,
    )

    magnitudes = np.sqrt(
        1.0 + flat * flat
    )

    phases = (
        encoding * np.arctan(flat)
    )

    amplitudes = (
        magnitudes
        * np.exp(1j * phases)
    )

    norms = np.sqrt(
        np.sum(
            np.abs(amplitudes) ** 2,
            axis=1,
            keepdims=True,
        )
    )

    require(
        np.all(norms > EPS),
        "Nulta norma kvantnog ulaza.",
    )

    amplitudes /= norms

    check_finite(
        amplitudes,
        "Quantum input amplitudes",
    )

    return amplitudes


# =============================================================================
# QUANTUM EVOLUTION
# =============================================================================

def evolve_quantum_batch(
    geometry,
    kernel,
    encoding,
):

    amplitudes = encode_quantum_states(
        geometry,
        encoding,
    )

    # Redovi predstavljaju transponovane vektore stanja.
    # Zato se koristi operator.T, bez konjugovanja.

    evolved = (
        amplitudes @ kernel.active_operator.T
    )

    born = np.abs(
        evolved
    ) ** 2

    totals = born.sum(
        axis=1,
        keepdims=True,
    )

    require(
        np.allclose(
            totals,
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Qiskit evolucija nije normalizovana.",
    )

    born /= totals

    return born


def extract_rotational_arms(probabilities):

    shaped = probabilities.reshape(
        -1,
        N_SCALES,
        N_ARMS,
    )

    # Prvi izlazni kanal predstavlja koherentni mod skala.
    # Ostali kanali predstavljaju njihove fazne razlike.

    collective = shaped[:, 0, :]

    differences = shaped[
        :,
        1:,
        :,
    ].sum(axis=1)

    arm_intensity = (
        collective + 0.5 * differences
    )

    arms = np.argmax(
        arm_intensity,
        axis=1,
    )

    return arms.astype(
        np.int64
    )


def build_quantum_features(
    geometry,
    kernel,
    encoding,
):

    n = len(geometry)

    probabilities = np.empty(
        (
            n,
            N_NUMBERS,
            ACTIVE_DIM,
        ),
        dtype=np.float64,
    )

    arms = np.empty(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    for start in range(
        0,
        n,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            n,
        )

        born = evolve_quantum_batch(
            geometry[start:end],
            kernel,
            encoding,
        )

        probabilities[start:end] = born.reshape(
            end - start,
            N_NUMBERS,
            ACTIVE_DIM,
        )

        arms[start:end] = extract_rotational_arms(
            born
        ).reshape(
            end - start,
            N_NUMBERS,
        )

    check_finite(
        probabilities,
        "Historical quantum probabilities",
    )

    require(
        np.all(
            (arms >= 0)
            & (arms < N_ARMS)
        ),
        "Neispravan rotacioni krak.",
    )

    return QuantumFeatures(
        probabilities=probabilities,
        arms=arms,
    )


# =============================================================================
# DIRECT QISKIT NEXT EVOLUTION
# =============================================================================
#
# Za konačnu predikciju svih 39 kandidata koristi se
# direktan Qiskit Statevector.evolve.
#
# =============================================================================

def direct_qiskit_next(
    last_geometry,
    kernel,
    encoding,
):

    amplitudes = encode_quantum_states(
        last_geometry,
        encoding,
    )

    require(
        amplitudes.shape
        == (N_NUMBERS, ACTIVE_DIM),
        "Neispravan oblik NEXT amplituda.",
    )

    probabilities = np.empty(
        (N_NUMBERS, ACTIVE_DIM),
        dtype=np.float64,
    )

    for number in range(N_NUMBERS):

        full_state = np.zeros(
            HILBERT_DIM,
            dtype=np.complex128,
        )

        full_state[ACTIVE_INDICES] = (
            amplitudes[number]
        )

        initial = Statevector(
            full_state
        )

        evolved = initial.evolve(
            kernel.circuit
        )

        data = np.asarray(
            evolved.data,
            dtype=np.complex128,
        )

        leakage = float(
            np.sum(
                np.abs(
                    data[INACTIVE_INDICES]
                ) ** 2
            )
        )

        require(
            leakage < 1.0e-10,
            "NEXT amplituda je izvan C6 prostora.",
        )

        born = np.abs(
            data[ACTIVE_INDICES]
        ) ** 2

        total = float(
            born.sum()
        )

        require(
            abs(total - 1.0) < 1.0e-9,
            "NEXT Statevector nije normalizovan.",
        )

        probabilities[number] = (
            born / total
        )

    arms = extract_rotational_arms(
        probabilities
    )

    return probabilities, arms


# =============================================================================
# QUANTUM PREDICTIVE MEMORY
# =============================================================================
#
# Za svaki poznati istorijski prelaz:
#
# 1. Priprema se kvantno stanje na osnovu prošlosti.
# 2. Kolo izračunava Bornove verovatnoće.
# 3. Tek zatim koristi se stvarni rezultat narednog kola.
#
# Formiraju se dva dijagonalna operatora gustine:
#
# rho_hit  = E[diag(p) | broj izvučen]
# rho_miss = E[diag(p) | broj nije izvučen]
#
# Prediktivna aktivnost određuje se preko tragova:
#
# Tr(rho_input * rho_hit)
# Tr(rho_input * rho_miss)
#
# Memorija je zajednička za svih 39 brojeva.
# Nema posebnog koeficijenta učestalosti za svaki broj.
#
# =============================================================================

def sector_of_draw(
    arms,
    occupation,
):

    return (
        np.sum(
            arms * occupation.astype(np.int64),
            axis=1,
        )
        % N_ARMS
    ).astype(np.int64)


def learn_quantum_memory(
    features,
    occupation,
    history_end,
):

    require(
        2 <= history_end <= len(occupation),
        "Neispravna granica ucenja.",
    )

    probabilities = features.probabilities[
        :history_end - 1
    ]

    arms = features.arms[
        :history_end - 1
    ]

    previous = occupation[
        :history_end - 1
    ]

    targets = occupation[
        1:history_end
    ]

    require(
        len(probabilities)
        == len(targets),
        "Neuskladjena kvantna memorija.",
    )

    hit_total = float(
        targets.sum()
    )

    miss_total = float(
        (1.0 - targets).sum()
    )

    require(
        hit_total > 0.0
        and miss_total > 0.0,
        "Prazna kvantna memorija.",
    )

    hit = np.einsum(
        "tnk,tn->k",
        probabilities,
        targets,
        optimize=True,
    ) / hit_total

    miss = np.einsum(
        "tnk,tn->k",
        probabilities,
        1.0 - targets,
        optimize=True,
    ) / miss_total

    hit /= hit.sum()
    miss /= miss.sum()

    require(
        np.all(hit >= 0.0)
        and np.all(miss >= 0.0),
        "Neispravne kvantne memorije.",
    )

    require(
        abs(float(hit.sum()) - 1.0) < 1.0e-10
        and abs(float(miss.sum()) - 1.0) < 1.0e-10,
        "Trag operatora gustine nije jedan.",
    )

    # Kolektivna rotacija stvarne sedmorke
    # u geometriji poznatoj pre njenog izvlačenja.

    previous_sector = sector_of_draw(
        arms,
        previous,
    )

    target_sector = sector_of_draw(
        arms,
        targets,
    )

    rotations = (
        target_sector - previous_sector
    ) % N_ARMS

    rotational_moment = complex(
        np.mean(
            C6_ROOTS[rotations]
        )
    )

    require(
        abs(rotational_moment) <= 1.0 + 1.0e-10,
        "Neispravan rotacioni moment.",
    )

    return QuantumMemory(
        hit=hit,
        miss=miss,
        rotational_moment=rotational_moment,
        transition_count=history_end - 1,
    )


# =============================================================================
# QUANTUM MEMORY OVERLAP
# =============================================================================

def memory_log_ratios(
    probabilities,
    memory,
):

    hit_overlap = np.einsum(
        "...k,k->...",
        probabilities,
        memory.hit,
        optimize=True,
    )

    miss_overlap = np.einsum(
        "...k,k->...",
        probabilities,
        memory.miss,
        optimize=True,
    )

    require(
        np.all(hit_overlap > 0.0)
        and np.all(miss_overlap > 0.0),
        "Nulti preklop kvantne memorije.",
    )

    ratios = (
        np.log(hit_overlap)
        - np.log(miss_overlap)
    )

    check_finite(
        ratios,
        "Quantum memory log ratios",
    )

    return ratios


def predictive_weights(
    log_ratios,
    power,
):

    require(
        power > 0.0,
        "Neispravan eksponent kvantne memorije.",
    )

    scores = power * log_ratios

    # Oduzimanje zajedničke konstante ne menja raspodelu
    # kombinacija sa tačno sedam elemenata.

    scores = scores - np.max(
        scores,
        axis=-1,
        keepdims=True,
    )

    weights = np.exp(
        scores
    )

    require(
        np.all(weights > 0.0),
        "Neispravne prediktivne tezine.",
    )

    check_finite(
        weights,
        "Predictive weights",
    )

    return weights


# =============================================================================
# COLLECTIVE C6 ROTATIONAL SECTORS
# =============================================================================
#
# Za kombinaciju S definiše se rotacioni sektor:
#
# Q(S) = sum_(i in S) arm_i mod 6
#
# Prethodno kolo određuje referentni sektor Q_previous.
#
# Naučeni kompleksni rotacioni moment:
#
# mu = E[exp(i*2*pi*(Q_next-Q_previous)/6)]
#
# Kolektivni faktor:
#
# F(q) = 1 + lambda * Re(mu * exp(-i*2*pi*delta/6))
#
# Za lambda < 1 faktor je strogo pozitivan.
#
# =============================================================================

def rotational_factors(
    memory,
    previous_sectors,
    coupling,
):

    require(
        0.0 <= coupling < 1.0,
        "Neispravna rotaciona sprega.",
    )

    previous_sectors = np.atleast_1d(
        previous_sectors
    ).astype(np.int64)

    delta = (
        ARM_INDICES[None, :]
        - previous_sectors[:, None]
    ) % N_ARMS

    factors = (
        1.0
        + coupling
        * np.real(
            memory.rotational_moment
            * np.conjugate(
                C6_ROOTS[delta]
            )
        )
    )

    require(
        np.all(factors > 0.0),
        "Neispravan C6 kolektivni faktor.",
    )

    check_finite(
        factors,
        "Rotational sector factors",
    )

    return factors


# =============================================================================
# EXACT JOINT DISTRIBUTION
# =============================================================================
#
# P(S) = F(Q(S)) * product_(i in S) w_i / Z
#
# |S| = 7
#
# Z je zbir masa svih kombinacija od sedam brojeva.
#
# Dinamičko stanje:
#
# D[k,q]
#
# k = koliko je brojeva izabrano
# q = kolektivni rotacioni sektor modulo 6
#
# =============================================================================

def exact_sector_partition_batch(
    weights,
    arms,
    required=DRAW_SIZE,
):

    require(
        weights.ndim == 2
        and arms.shape == weights.shape,
        "Neispravne dimenzije sektorske particije.",
    )

    batch, size = weights.shape

    require(
        0 <= required <= size,
        "Nemoguca kardinalnost.",
    )

    require(
        np.all(
            (arms >= 0)
            & (arms < N_ARMS)
        ),
        "Neispravan sektor broja.",
    )

    dp = np.zeros(
        (
            batch,
            required + 1,
            N_ARMS,
        ),
        dtype=np.float64,
    )

    dp[:, 0, 0] = 1.0

    for index in range(size):

        maximum = min(
            required,
            index + 1,
        )

        if maximum == 0:
            continue

        source_sectors = (
            ARM_INDICES[None, :]
            - arms[:, index, None]
        ) % N_ARMS

        previous = dp[
            :,
            :maximum,
            :,
        ]

        rotated = np.take_along_axis(
            previous,
            source_sectors[:, None, :],
            axis=2,
        )

        dp[
            :,
            1:maximum + 1,
            :,
        ] += (
            weights[:, index, None, None]
            * rotated
        )

    partition = dp[
        :,
        required,
        :,
    ]

    check_finite(
        partition,
        "C6 sector partition",
    )

    require(
        np.all(partition >= 0.0),
        "Negativna sektorska masa.",
    )

    return partition


# =============================================================================
# INDEPENDENT ROOTS-OF-UNITY NORMALIZATION
# =============================================================================
#
# Druga nezavisna normalizacija koristi C6 karaktere.
#
# G_j(z) = product_i (1 + w_i * omega^(j*arm_i) * z)
#
# Koeficijent uz z^7 daje Fourierovu transformaciju
# sektorskih masa.
#
# Inverzijom se dobijaju svih šest sektora.
#
# =============================================================================

def independent_sector_partition(
    weights,
    arms,
    required=DRAW_SIZE,
):

    spectral = np.zeros(
        N_ARMS,
        dtype=np.complex128,
    )

    for mode in range(N_ARMS):

        coefficients = np.zeros(
            required + 1,
            dtype=np.complex128,
        )

        coefficients[0] = 1.0

        for index in range(len(weights)):

            value = (
                weights[index]
                * C6_ROOTS[
                    (mode * int(arms[index]))
                    % N_ARMS
                ]
            )

            coefficients[1:] += (
                value * coefficients[:-1].copy()
            )

        spectral[mode] = coefficients[
            required
        ]

    sectors = np.fft.fft(
        spectral
    ) / N_ARMS

    tolerance = (
        1.0e-9
        * max(
            1.0,
            abs(spectral[0]),
        )
    )

    require(
        float(
            np.max(
                np.abs(sectors.imag)
            )
        ) <= tolerance,
        "Neispravna kompleksna sektorska inverzija.",
    )

    require(
        float(np.min(sectors.real))
        >= -tolerance,
        "Neispravna Fourierova sektorska masa.",
    )

    return np.maximum(
        sectors.real,
        0.0,
    )


# =============================================================================
# EVALUATION DATA
# =============================================================================

def prepare_evaluation(
    features,
    occupation,
    memory,
    target_start,
    target_end,
):

    require(
        1 <= target_start < target_end <= len(occupation),
        "Neispravne granice evaluacije.",
    )

    probabilities = features.probabilities[
        target_start - 1:
        target_end - 1
    ]

    arms = features.arms[
        target_start - 1:
        target_end - 1
    ]

    previous = occupation[
        target_start - 1:
        target_end - 1
    ]

    targets = occupation[
        target_start:
        target_end
    ]

    log_ratios = memory_log_ratios(
        probabilities,
        memory,
    )

    previous_sectors = sector_of_draw(
        arms,
        previous,
    )

    target_sectors = sector_of_draw(
        arms,
        targets,
    )

    return EvaluationData(
        log_ratios=log_ratios,
        arms=arms,
        previous_sectors=previous_sectors,
        target_sectors=target_sectors,
        targets=targets,
    )


# =============================================================================
# NEGATIVE LOG LIKELIHOOD
# =============================================================================

def nll_from_partition(
    weights,
    sector_partition,
    factors,
    evaluation,
):

    normalization = np.sum(
        sector_partition * factors,
        axis=1,
    )

    require(
        np.all(normalization > 0.0),
        "Nulta normalizacija zajednicke raspodele.",
    )

    rows = np.arange(
        len(weights)
    )

    target_factor = factors[
        rows,
        evaluation.target_sectors,
    ]

    target_log_mass = (
        np.sum(
            np.log(weights)
            * evaluation.targets,
            axis=1,
        )
        + np.log(target_factor)
    )

    log_probability = (
        target_log_mass
        - np.log(normalization)
    )

    require(
        np.all(
            np.isfinite(log_probability)
        ),
        "Neispravna log-verovatnoca.",
    )

    require(
        np.all(log_probability < 1.0e-8),
        "Verovatnoca kombinacije veca je od jedan.",
    )

    return float(
        -np.mean(log_probability)
    )


def evaluate_parameters(
    evaluation,
    memory,
    parameters,
):

    weights = predictive_weights(
        evaluation.log_ratios,
        parameters.memory_power,
    )

    sector_partition = exact_sector_partition_batch(
        weights,
        evaluation.arms,
    )

    factors = rotational_factors(
        memory,
        evaluation.previous_sectors,
        parameters.sector_coupling,
    )

    return nll_from_partition(
        weights,
        sector_partition,
        factors,
        evaluation,
    )


# =============================================================================
# CHRONOLOGICAL HYPERPARAMETER SELECTION
# =============================================================================

def select_parameters(
    geometry,
    occupation,
    train_end,
    validation_end,
):

    best_nll = float("inf")

    best_parameters = None

    # Tokom validacije ne pripremaju se test ulazi.

    available_geometry = geometry[
        :validation_end
    ]

    available_occupation = occupation[
        :validation_end
    ]

    for dispersion in DISPERSION_STRENGTHS:

        kernel = build_quantum_kernel(
            dispersion
        )

        for encoding in ENCODING_STRENGTHS:

            features = build_quantum_features(
                available_geometry,
                kernel,
                encoding,
            )

            memory = learn_quantum_memory(
                features,
                available_occupation,
                train_end,
            )

            evaluation = prepare_evaluation(
                features,
                available_occupation,
                memory,
                train_end,
                validation_end,
            )

            sector_tables = {
                coupling: rotational_factors(
                    memory,
                    evaluation.previous_sectors,
                    coupling,
                )
                for coupling in SECTOR_COUPLINGS
            }

            for power in MEMORY_POWERS:

                weights = predictive_weights(
                    evaluation.log_ratios,
                    power,
                )

                sector_partition = (
                    exact_sector_partition_batch(
                        weights,
                        evaluation.arms,
                    )
                )

                for coupling in SECTOR_COUPLINGS:

                    factors = sector_tables[
                        coupling
                    ]

                    nll = nll_from_partition(
                        weights,
                        sector_partition,
                        factors,
                        evaluation,
                    )

                    if nll < best_nll:

                        best_nll = nll

                        best_parameters = Parameters(
                            encoding=encoding,
                            dispersion=dispersion,
                            memory_power=power,
                            sector_coupling=coupling,
                        )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return best_parameters, best_nll


# =============================================================================
# EXACT GLOBAL MAP
# =============================================================================
#
# Maksimizacija:
#
# sum_(i in S) log(w_i) + log(F(Q(S)))
#
# uz uslove:
#
# |S| = 7
# Q(S) = sum arm_i mod 6
# maksimalno četiri uzastopna broja.
#
# DP stanje:
#
# (broj izabranih elemenata,
#  rotacioni sektor,
#  trenutna dužina uzastopnog niza)
#
# Svaki broj ima dve mogućnosti:
#
# 0. Nije uključen.
# 1. Uključen je.
#
# =============================================================================

def update_map_state(
    table,
    key,
    score,
    selected,
):

    existing = table.get(
        key
    )

    if existing is None:

        table[key] = (
            score,
            selected,
        )

    elif score > existing[0]:

        table[key] = (
            score,
            selected,
        )

    elif (
        score == existing[0]
        and selected < existing[1]
    ):

        table[key] = (
            score,
            selected,
        )


def exact_global_map(
    weights,
    arms,
    factors,
    required=DRAW_SIZE,
    max_run=MAX_CONSECUTIVE,
):

    size = len(weights)

    require(
        len(arms) == size,
        "MAP: neispravan broj sektora.",
    )

    require(
        len(factors) == N_ARMS,
        "MAP: neispravna sektorska raspodela.",
    )

    require(
        0 <= required <= size,
        "MAP: neispravna kardinalnost.",
    )

    require(
        max_run >= 1,
        "MAP: neispravna duzina niza.",
    )

    require(
        np.all(weights > 0.0)
        and np.all(factors > 0.0),
        "MAP: masa mora biti pozitivna.",
    )

    log_weights = np.log(
        weights
    )

    log_factors = np.log(
        factors
    )

    current = {
        (0, 0, 0): (
            0.0,
            (),
        )
    }

    for index in range(size):

        number = index + 1

        remaining = (
            size - index - 1
        )

        following = {}

        number_arm = int(
            arms[index]
        )

        for (
            selected_count,
            sector,
            run,
        ), (
            score,
            selected,
        ) in current.items():

            # -------------------------------------------------------------
            # Broj nije uključen.
            # -------------------------------------------------------------

            if selected_count + remaining >= required:

                key = (
                    selected_count,
                    sector,
                    0,
                )

                update_map_state(
                    following,
                    key,
                    score,
                    selected,
                )

            # -------------------------------------------------------------
            # Broj je uključen.
            # -------------------------------------------------------------

            if selected_count >= required:
                continue

            if run >= max_run:
                continue

            new_count = (
                selected_count + 1
            )

            if new_count + remaining < required:
                continue

            new_sector = (
                sector + number_arm
            ) % N_ARMS

            new_run = run + 1

            new_score = (
                score + log_weights[index]
            )

            new_selected = (
                selected + (number,)
            )

            key = (
                new_count,
                new_sector,
                new_run,
            )

            update_map_state(
                following,
                key,
                new_score,
                new_selected,
            )

        require(
            len(following) > 0,
            "MAP nema dostupnih stanja.",
        )

        current = following

    candidates = []

    for (
        selected_count,
        sector,
        run,
    ), (
        score,
        selected,
    ) in current.items():

        if selected_count != required:
            continue

        full_score = (
            score + log_factors[sector]
        )

        candidates.append(
            (
                float(full_score),
                selected,
                sector,
            )
        )

    require(
        len(candidates) > 0,
        "Ne postoji dozvoljena NEXT kombinacija.",
    )

    best_score, best_numbers, best_sector = min(
        candidates,
        key=lambda item: (
            -item[0],
            item[1],
        ),
    )

    return (
        best_numbers,
        best_score,
        best_sector,
    )


# =============================================================================
# INDEPENDENT UNCONSTRAINED MAXIMUM
# =============================================================================
#
# Nezavisna provera koristi drugačiju strukturu.
#
# Brojevi se grupišu prema kvantnom rotacionom kraku.
# Unutar svakog kraka za izbor k brojeva dovoljan je
# proizvod njegovih k najvećih lokalnih masa.
#
# Zatim se kombinuju svih šest krakova.
#
# =============================================================================

def independent_sector_maximum(
    weights,
    arms,
    factors,
    required=DRAW_SIZE,
):

    dp = np.full(
        (required + 1, N_ARMS),
        -np.inf,
        dtype=np.float64,
    )

    dp[0, 0] = 0.0

    for arm in range(N_ARMS):

        local_weights = weights[
            arms == arm
        ]

        local_scores = np.sort(
            np.log(local_weights)
        )[::-1]

        limit = min(
            required,
            len(local_scores),
        )

        prefix = np.zeros(
            limit + 1,
            dtype=np.float64,
        )

        if limit > 0:

            prefix[1:] = np.cumsum(
                local_scores[:limit]
            )

        updated = np.full_like(
            dp,
            -np.inf,
        )

        for count in range(limit + 1):

            shift = (
                arm * count
            ) % N_ARMS

            moved = np.roll(
                dp[:required + 1 - count],
                shift=shift,
                axis=1,
            )

            updated[count:] = np.maximum(
                updated[count:],
                moved + prefix[count],
            )

        dp = updated

    return float(
        np.max(
            dp[required]
            + np.log(factors)
        )
    )


# =============================================================================
# COMBINATION CHECKS
# =============================================================================

def longest_run(numbers):

    if len(numbers) == 0:
        return 0

    best = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        best = max(
            best,
            current,
        )

    return best


def verify_combination(numbers):

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi duplikate.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan dozvoljenog opsega.",
    )

    require(
        tuple(sorted(numbers)) == numbers,
        "NEXT nije uredjen.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT sadrzi vise od cetiri uzastopna broja.",
    )


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    geometry,
    occupation,
    kernel,
    features,
    memory,
    parameters,
):

    # Direktna Qiskit simulacija poslednjeg poznatog stanja.

    probabilities, arms = direct_qiskit_next(
        geometry[-1],
        kernel,
        parameters.encoding,
    )

    require(
        np.allclose(
            probabilities,
            features.probabilities[-1],
            atol=1.0e-10,
            rtol=1.0e-9,
        ),
        "Direktna i vektorizovana Qiskit evolucija se razlikuju.",
    )

    log_ratios = memory_log_ratios(
        probabilities,
        memory,
    )

    weights = predictive_weights(
        log_ratios,
        parameters.memory_power,
    )

    previous_sector = int(
        np.sum(
            arms * occupation[-1].astype(np.int64)
        ) % N_ARMS
    )

    factors = rotational_factors(
        memory,
        np.array(
            [previous_sector],
            dtype=np.int64,
        ),
        parameters.sector_coupling,
    )[0]

    # -------------------------------------------------------------------------
    # Dve nezavisne normalizacije.
    # -------------------------------------------------------------------------

    sectors = exact_sector_partition_batch(
        weights[None, :],
        arms[None, :],
    )[0]

    independent = independent_sector_partition(
        weights,
        arms,
    )

    tolerance = (
        1.0e-9
        * max(
            1.0,
            float(sectors.sum()),
        )
    )

    require(
        np.max(
            np.abs(sectors - independent)
        ) < tolerance,
        "Nezavisne C6 normalizacije se ne slazu.",
    )

    normalization = float(
        np.dot(
            sectors,
            factors,
        )
    )

    require(
        np.isfinite(normalization)
        and normalization > 0.0,
        "NEXT normalizacija nije ispravna.",
    )

    sector_probabilities = (
        sectors * factors / normalization
    )

    require(
        abs(
            float(sector_probabilities.sum())
            - 1.0
        ) < 1.0e-10,
        "Zbir sektorskih verovatnoca nije jedan.",
    )

    # -------------------------------------------------------------------------
    # Neograničeni globalni maksimum.
    # -------------------------------------------------------------------------

    free_numbers, free_score, free_sector = (
        exact_global_map(
            weights,
            arms,
            factors,
            required=DRAW_SIZE,
            max_run=DRAW_SIZE,
        )
    )

    independent_score = independent_sector_maximum(
        weights,
        arms,
        factors,
    )

    require(
        math.isclose(
            free_score,
            independent_score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Nezavisna provera globalnog maksimuma nije uspela.",
    )

    # -------------------------------------------------------------------------
    # Tačan maksimum uz najviše četiri uzastopna broja.
    # -------------------------------------------------------------------------

    numbers, score, sector = exact_global_map(
        weights,
        arms,
        factors,
        required=DRAW_SIZE,
        max_run=MAX_CONSECUTIVE,
    )

    verify_combination(
        numbers
    )

    require(
        score <= free_score + 1.0e-9,
        "Ograniceni MAP je veci od neogranicenog.",
    )

    if longest_run(free_numbers) <= MAX_CONSECUTIVE:

        require(
            math.isclose(
                free_score,
                score,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "MAP je promenjen bez aktivnog ogranicenja.",
        )

    indices = np.asarray(
        numbers,
        dtype=np.int64,
    ) - 1

    direct_sector = int(
        arms[indices].sum() % N_ARMS
    )

    require(
        direct_sector == sector,
        "Pogresan rotacioni sektor NEXT kombinacije.",
    )

    direct_score = (
        float(
            np.log(
                weights[indices]
            ).sum()
        )
        + math.log(
            factors[sector]
        )
    )

    require(
        math.isclose(
            score,
            direct_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Direktna i MAP masa se razlikuju.",
    )

    log_probability = (
        score - math.log(normalization)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    return (
        numbers,
        weights,
        arms,
        sector_probabilities,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL SPLIT
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        train_end >= max(WINDOWS),
        "Nedovoljna istorija za sve četiri skale.",
    )

    require(
        train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return train_end, validation_end


# =============================================================================
# PROCESS ONE CSV
# =============================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    geometry = build_temporal_geometry(
        occupation
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        geometry,
        occupation,
        train_end,
        validation_end,
    )

    # -------------------------------------------------------------------------
    # 2. Zaključavanje parametara.
    # -------------------------------------------------------------------------

    kernel = build_quantum_kernel(
        parameters.dispersion
    )

    features = build_quantum_features(
        geometry,
        kernel,
        parameters.encoding,
    )

    # -------------------------------------------------------------------------
    # 3. Nezavisni test.
    #
    # Memorija se formira samo iz podataka koji prethode testu.
    # -------------------------------------------------------------------------

    test_memory = learn_quantum_memory(
        features,
        occupation,
        validation_end,
    )

    test_evaluation = prepare_evaluation(
        features,
        occupation,
        test_memory,
        validation_end,
        n,
    )

    test_nll = evaluate_parameters(
        test_evaluation,
        test_memory,
        parameters,
    )

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 4. Završno učenje na svim istorijskim prelazima.
    # -------------------------------------------------------------------------

    final_memory = learn_quantum_memory(
        features,
        occupation,
        n,
    )

    require(
        final_memory.transition_count == n - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    # -------------------------------------------------------------------------
    # 5. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        weights,
        arms,
        sectors,
        log_probability,
        free_numbers,
    ) = predict_next(
        geometry,
        occupation,
        kernel,
        features,
        final_memory,
        parameters,
    )

    memory_signature = np.concatenate(
        (
            final_memory.hit,
            final_memory.miss,
            np.array(
                [
                    final_memory.rotational_moment.real,
                    final_memory.rotational_moment.imag,
                ],
                dtype=np.float64,
            ),
        )
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Prelazi:", final_memory.transition_count)
        print("Encoding:", parameters.encoding)
        print("Dispersion:", parameters.dispersion)
        print("Memory power:", parameters.memory_power)
        print("Sector coupling:", parameters.sector_coupling)
        print("Rotational moment:", final_memory.rotational_moment)
        print("Sector probabilities:", sectors)
        print("NEXT log P:", log_probability)
        print("Unconstrained MAP:", format_numbers(free_numbers))

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_weights=weights.copy(),
        next_arms=arms.copy(),
        next_sectors=sectors.copy(),
        memory_signature=memory_signature,
        history=draws.copy(),
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
    )


# =============================================================================
# INTERNAL CHECK: C6 SYMMETRY
# =============================================================================

def check_c6_symmetry():

    fourier = c6_fourier()

    shift = np.roll(
        np.eye(
            N_ARMS,
            dtype=np.complex128,
        ),
        shift=1,
        axis=0,
    )

    identity = np.eye(
        N_ARMS,
        dtype=np.complex128,
    )

    require(
        np.allclose(
            np.linalg.matrix_power(
                shift,
                N_ARMS,
            ),
            identity,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "C6 rotacija se ne zatvara posle sest koraka.",
    )

    diagonalized = (
        fourier
        @ shift
        @ fourier.conj().T
    )

    expected = np.diag(
        np.conjugate(
            C6_ROOTS
        )
    )

    require(
        np.allclose(
            diagonalized,
            expected,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "C6 Fourierova dijagonalizacija nije ispravna.",
    )


# =============================================================================
# INTERNAL CHECK: TEMPORAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (190, N_NUMBERS),
        dtype=np.float64,
    )

    for t in range(len(occupation)):

        indices = (
            5 * t
            + 4 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1.0

    full = build_temporal_geometry(
        occupation
    )

    for cutoff in (1, 7, 25, 80, 163, 185):

        partial = build_temporal_geometry(
            occupation[:cutoff]
        )

        require(
            np.allclose(
                partial,
                full[:cutoff],
                atol=1.0e-12,
                rtol=1.0e-12,
            ),
            "Buduci podaci uticu na raniju geometriju.",
        )


# =============================================================================
# INTERNAL CHECK: QISKIT SIMULATION
# =============================================================================

def check_quantum_circuit():

    kernel = build_quantum_kernel(
        0.85
    )

    values = np.arange(
        N_NUMBERS * N_SCALES * N_ARMS,
        dtype=np.float64,
    )

    geometry = (
        np.sin(values * 0.17)
        + 0.3 * np.cos(values * 0.41)
    ).reshape(
        N_NUMBERS,
        N_SCALES,
        N_ARMS,
    )

    direct, direct_arms = direct_qiskit_next(
        geometry,
        kernel,
        1.35,
    )

    batch = evolve_quantum_batch(
        geometry,
        kernel,
        1.35,
    )

    require(
        np.allclose(
            direct,
            batch,
            atol=1.0e-10,
            rtol=1.0e-9,
        ),
        "Qiskit Statevector i Operator se ne slazu.",
    )

    require(
        np.allclose(
            direct.sum(axis=1),
            1.0,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Bornova raspodela nije normalizovana.",
    )

    require(
        np.all(
            (direct_arms >= 0)
            & (direct_arms < N_ARMS)
        ),
        "Pogresna kvantna orijentacija.",
    )

    reversed_geometry = geometry[
        :,
        :,
        ::-1,
    ].copy()

    reversed_probabilities = evolve_quantum_batch(
        reversed_geometry,
        kernel,
        1.35,
    )

    difference = float(
        np.max(
            np.abs(
                direct - reversed_probabilities
            )
        )
    )

    require(
        difference > 1.0e-8,
        "Kolo ne razlikuje vremenski smer.",
    )


# =============================================================================
# INTERNAL CHECK: EXACT NORMALIZATION AND MAP
# =============================================================================

def check_exact_distribution():

    size = 12
    required = 7

    positions = np.arange(
        size,
        dtype=np.float64,
    )

    weights = (
        0.35
        + np.sin(
            0.37 * positions + 0.11
        ) ** 2
        + 0.1 * positions / size
    )

    arms = np.array(
        [
            0, 4, 1, 2, 5, 3,
            1, 0, 5, 2, 4, 3,
        ],
        dtype=np.int64,
    )

    factors = np.array(
        [
            1.10,
            0.87,
            1.13,
            0.94,
            1.17,
            0.91,
        ],
        dtype=np.float64,
    )

    sectors = exact_sector_partition_batch(
        weights[None, :],
        arms[None, :],
        required=required,
    )[0]

    independent = independent_sector_partition(
        weights,
        arms,
        required=required,
    )

    brute_sectors = np.zeros(
        N_ARMS,
        dtype=np.float64,
    )

    brute_maximum = -np.inf
    brute_free_maximum = -np.inf

    for selected in combinations(
        range(size),
        required,
    ):

        indices = np.asarray(
            selected,
            dtype=np.int64,
        )

        sector = int(
            arms[indices].sum() % N_ARMS
        )

        mass = float(
            np.prod(
                weights[indices]
            )
        )

        brute_sectors[sector] += mass

        score = math.log(
            mass * factors[sector]
        )

        brute_free_maximum = max(
            brute_free_maximum,
            score,
        )

        numbers = tuple(
            index + 1
            for index in selected
        )

        if longest_run(numbers) <= MAX_CONSECUTIVE:

            brute_maximum = max(
                brute_maximum,
                score,
            )

    require(
        np.allclose(
            sectors,
            brute_sectors,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "C6 particija se ne slaze sa enumeracijom.",
    )

    require(
        np.allclose(
            independent,
            brute_sectors,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Fourierova particija nije ispravna.",
    )

    numbers, score, sector = exact_global_map(
        weights,
        arms,
        factors,
        required=required,
        max_run=MAX_CONSECUTIVE,
    )

    require(
        math.isclose(
            score,
            brute_maximum,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Ograniceni globalni maksimum nije ispravan.",
    )

    free_score = independent_sector_maximum(
        weights,
        arms,
        factors,
        required=required,
    )

    require(
        math.isclose(
            free_score,
            brute_free_maximum,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Neograniceni globalni maksimum nije ispravan.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "Greska pri ogranicenju uzastopnih brojeva.",
    )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases():

    size = 10

    weights = np.ones(
        size,
        dtype=np.float64,
    )

    arms = np.zeros(
        size,
        dtype=np.int64,
    )

    factors = np.ones(
        N_ARMS,
        dtype=np.float64,
    )

    for required in (
        0,
        1,
        3,
        7,
        10,
    ):

        sectors = exact_sector_partition_batch(
            weights[None, :],
            arms[None, :],
            required=required,
        )[0]

        expected = math.comb(
            size,
            required,
        )

        require(
            math.isclose(
                sectors[0],
                float(expected),
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ),
            "Neispravna granicna kardinalnost.",
        )

        require(
            np.all(sectors[1:] == 0.0),
            "Pojavila se masa u nemogucem sektoru.",
        )

    numbers, score, sector = exact_global_map(
        weights,
        arms,
        factors,
        required=7,
        max_run=4,
    )

    require(
        len(numbers) == 7
        and longest_run(numbers) <= 4,
        "Neispravan granicni MAP.",
    )

    require(
        abs(score) < 1.0e-12,
        "Neispravna granicna log-masa.",
    )

    require(
        sector == 0,
        "Neispravan granicni sektor.",
    )


def run_internal_checks():

    check_c6_symmetry()

    check_temporal_causality()

    check_quantum_circuit()

    check_exact_distribution()

    check_boundary_cases()


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        memory_difference = float(
            np.max(
                np.abs(
                    first.memory_signature
                    - second.memory_signature
                )
            )
        )

        weight_difference = float(
            np.max(
                np.abs(
                    first.next_weights
                    - second.next_weights
                )
            )
        )

        sector_difference = float(
            np.max(
                np.abs(
                    first.next_sectors
                    - second.next_sectors
                )
            )
        )

        same_arms = np.array_equal(
            first.next_arms,
            second.next_arms,
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            memory_difference < 1.0e-11
            and weight_difference < 1.0e-11
            and sector_difference < 1.0e-11
            and same_arms
        ):

            print("Razlicite istorije daju isti model.")
            print("Proveriti degeneraciju kvantne memorije.")

        elif (
            weight_difference < 1.0e-11
            and sector_difference < 1.0e-11
            and same_arms
        ):

            print("Memorije se razlikuju.")
            print("Izlazne raspodele su numericki jednake.")

        else:

            print("Razlicite kvantne raspodele.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Memory difference:",
                memory_difference,
            )

            print(
                "Weight difference:",
                weight_difference,
            )

            print(
                "Sector difference:",
                sector_difference,
            )

            print(
                "Same arms:",
                same_arms,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Snowflake Fractal Symmetry V1")
    print("C6 Symmetry | Fractal Scales 6, 18, 54, 162")
    print("Qiskit 5 Qubits | Coherent Scale Interference")
    print("Six Rotational Sectors | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Snowflake Fractal Symmetry V1
C6 Symmetry | Fractal Scales 6, 18, 54, 162
Qiskit 5 Qubits | Coherent Scale Interference
Six Rotational Sectors | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54827273
TEST       | NLL 16.54870740
NEXT       | 01 04 05 08 11 27 38

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54845051
TEST       | NLL 16.54842410
NEXT       | 02 05 08 13 14 26 27

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54779314
TEST       | NLL 16.55199135
NEXT       | 11 16 21 22 26 32 37

==================================================================
"""



"""
— šestostruka rotacionu simetriju (C_6) i fraktalna samosličnost Kochove pahuljice.

Za moj NEXT:
- Svaki od 39 brojeva dobija šestokraku vremensku strukturu.
- Obrasci pojavljivanja analiziraju se na skalama od 6, 18, 54 i 162 kola.
- Kvantne rotacije izdvajaju zajedničke obrasce i odstupanja između skala.
- Qiskit interferencija povezuje četiri nivoa samosličnosti.
- Zajednička raspodela određuje optimalnu sedmorku.
Posebno čuvam vremenski smer, jer rotirani istorijski obrasci ne moraju imati istu prediktivnu vrednost.

Kvantno prediktivno jezgro bez klasičnog ML-a. 
Korisnost fraktalne strukture proveravam hronološkom validacijom.

Pravila za isporuku i razrada kako da kvantno kolo razlikuje obrasce koji imaju isti oblik, ali se javljaju u različitom redosledu.


- Šestostruka ciklična simetrija (C_6).
- Četiri nivoa samosličnosti — 6, 18, 54 i 162 kola.
- Qiskit sa 5 kubita i 24 aktivna bazna stanja.
- Kvantna interferencija između vremenskih skala.
- Kvantna memorija istorijskih prelaza.
- Zajednička raspodela sedam brojeva sa šest kolektivnih rotacionih sektora.
- Egzaktna normalizacija i globalni MAP.

Klasični deo obrađuje istoriju, bira parametre i izračunava maksimum raspodele.

Kolektivna rotaciona geometrija. Izbor jednog broja može promeniti vrednost čitave sedmorke preko njenog zajedničkog \(C_6\) sektora.

Ugrađene su provere vremenske kauzalnosti, Qiskit amplituda, dve nezavisne normalizacije i globalnog maksimuma. 
Fraktalna struktura predstavlja moju adaptaciju ideje pahuljice, a njena prediktivna vrednost ostaje predmet validacije i testa.
"""
