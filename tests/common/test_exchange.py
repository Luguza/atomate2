"""Tests for the Heisenberg exchange workflow.

The material is a toy MnO cell (CsCl type, Mn on a simple cubic lattice). A model
static maker stands in for DFT and gives each ordering its energy under known
exchange constants J1 and J2, so a converged fit must recover them, with J3 zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose

import numpy as np
import orjson
import pytest
from emmet.core.tasks import OutputDoc, TaskDoc
from jobflow import Job, Maker, OnMissing, job, run_locally
from monty.json import MontyDecoder, jsanitize
from pymatgen.core import Lattice, Structure
from pymatgen.io.vampire import VampireOutput
from pymatgen.io.vasp.inputs import Kpoints

from atomate2.common.flows.exchange import BaseExchangeMaker
from atomate2.common.jobs import exchange as exchange_jobs
from atomate2.common.jobs.exchange import (
    design_matrix,
    judge_round,
    map_orderings,
    prepare_candidates,
    queue_round,
    required_divisions,
    run_shell_round,
    select_orderings,
)
from atomate2.common.schemas.exchange import (
    CandidatePool,
    ExchangeDocument,
    ExchangeFit,
    critical_temperature_or_none,
)
from atomate2.vampire.jobs import VampireMaker
from atomate2.vasp.flows.exchange import ExchangeMaker

LATTICE_CONSTANT = 4.0  # Angstrom
MOMENT = 3.0  # muB on each Mn
MODEL_CUTOFF = 6.0  # Angstrom: couples the 4 and 5.66 Angstrom Mn-Mn bonds, not 6.93
E0 = -5.0  # eV per Mn
J1 = -2.0  # meV/muB^2, nearest Mn-Mn bond
J2 = 0.3  # meV/muB^2, second-nearest Mn-Mn bond
DEFAULT_MAGMOMS = {"Mn": MOMENT}
# Three shell steps, J1 to J3, so the loop can confirm that J3 adds nothing.
MAX_SHELLS = 3
SHELL_STEPS = [1, 2, 3]
MESH = (4, 4, 4)

# Per ordering: the supercell and the spin sign of the Mn at lattice vector n.
ORDERINGS = {
    "fm": ((1, 1, 1), lambda _n: 1),
    "a_afm": ((2, 1, 1), lambda n: (-1) ** n[0]),
    "c_afm": ((2, 2, 1), lambda n: (-1) ** (n[0] + n[1])),
    "g_afm": ((2, 2, 2), lambda n: (-1) ** sum(n)),
}
# Spin signs of the Mn at (0,0,0), (0,0,1), (0,1,0), ... (1,1,1) of a 2x2x2 supercell,
# chosen for distinct spin products up to J3.
CUBE_PATTERNS = [
    (1, 1, 1, 1, 1, 1, -1, -1),
    (1, 1, 1, 1, 1, -1, -1, 1),
    (1, 1, 1, 1, 1, -1, -1, -1),
    (1, 1, 1, -1, 1, -1, -1, 1),
    (1, 1, 1, -1, 1, -1, -1, -1),
    (1, 1, 1, -1, -1, 1, 1, -1),
    (1, 1, 1, -1, -1, 1, -1, -1),
]


def make_ordering(parent: Structure, scaling, spin_sign) -> Structure:
    """Return the supercell `scaling` of `parent` with Mn moments `spin_sign`."""
    supercell = parent * scaling
    origin = supercell[0].coords
    magmoms = []
    for site in supercell:
        lattice_vector = [round(x) for x in (site.coords - origin) / LATTICE_CONSTANT]
        is_mn = site.specie.symbol == "Mn"
        magmoms.append(MOMENT * spin_sign(lattice_vector) if is_mn else 0.0)
    supercell.add_site_property("magmom", magmoms)
    return supercell


def cube_ordering(parent: Structure, pattern: tuple[int, ...]) -> Structure:
    return make_ordering(
        parent, (2, 2, 2), lambda n: pattern[4 * (n[0] % 2) + 2 * (n[1] % 2) + n[2] % 2]
    )


def make_orderings(parent: Structure) -> list[Structure]:
    named = [make_ordering(parent, *ordering) for ordering in ORDERINGS.values()]
    return named + [cube_ordering(parent, pattern) for pattern in CUBE_PATTERNS]


def model_energy(structure: Structure) -> float:
    """Total energy (eV) of `structure` under E0, J1 and J2, from its Mn moments."""
    moments = structure.site_properties["magmom"]
    is_mn = [site.specie.symbol == "Mn" for site in structure]
    energy = E0 * sum(is_mn)
    centers, neighbors, _images, distances = structure.get_neighbor_list(MODEL_CUTOFF)
    for i, j, distance in zip(centers, neighbors, distances, strict=True):
        if is_mn[i] and is_mn[j]:
            exchange = J1 if isclose(distance, LATTICE_CONSTANT) else J2
            # Each bond is met from both ends.
            energy -= exchange * moments[i] * moments[j] / 1000 / 2
    return energy


@dataclass
class ModelStaticMaker(Maker):
    """Stands in for DFT: each ordering gets its model energy and keeps its moments.

    `ferromagnetic_shift` (eV per Mn) is an energy the Heisenberg model cannot fit.
    Supercells of `failing_atom_count` atoms fail.
    """

    name: str = "model static"
    ferromagnetic_shift: float = 0.0
    failing_atom_count: int = 0

    @job
    def make(self, structure: Structure) -> TaskDoc:
        if len(structure) == self.failing_atom_count:
            raise RuntimeError("SCF did not converge")
        energy = model_energy(structure)
        if all(moment >= 0 for moment in structure.site_properties["magmom"]):
            energy += self.ferromagnetic_shift * structure.composition["Mn"]
        return TaskDoc(
            structure=structure,
            output=OutputDoc(energy=energy, structure=structure),
            dir_name="model",
            calcs_reversed=[],
        )


@dataclass
class ModelExchangeMaker(BaseExchangeMaker):
    """The exchange flow with model statics in place of DFT."""

    static_maker: ModelStaticMaker = field(default_factory=ModelStaticMaker)
    default_magmoms: dict[str, float] | None = field(
        default_factory=lambda: dict(DEFAULT_MAGMOMS)
    )
    max_shells: int = MAX_SHELLS

    def make_static(self, ordering: Structure, kpoint_basis: np.ndarray) -> Job:
        return self.static_maker.make(ordering)


@dataclass
class ModelRelaxMaker(Maker):
    """Stands in for a DFT relaxation: returns the structure unchanged."""

    name: str = "model relax"

    @job
    def make(self, structure: Structure) -> TaskDoc:
        return TaskDoc(
            structure=structure,
            output=OutputDoc(energy=model_energy(structure), structure=structure),
            dir_name="model",
            calcs_reversed=[],
        )


class ModelEnumerator:
    """Stands in for MagneticStructureEnumerator, which needs enumlib."""

    def __init__(self, structure: Structure, **_kwargs):
        self.ordered_structures = make_orderings(structure)


@pytest.fixture
def parent() -> Structure:
    return Structure(
        Lattice.cubic(LATTICE_CONSTANT), ["Mn", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


@pytest.fixture
def model_enumerator(monkeypatch):
    monkeypatch.setattr(exchange_jobs, "MagneticStructureEnumerator", ModelEnumerator)


def run_loop(parent: Structure, maker: ModelExchangeMaker, store) -> ExchangeFit:
    """Run the shell loop on the toy orderings and return its final fit."""
    pool = CandidatePool(
        candidates=make_orderings(parent),
        parent_kpoint_mesh=MESH,
        shell_steps=SHELL_STEPS,
    )
    loop = run_shell_round(maker, parent, pool, pool.candidates, [], [], step=1)
    run_locally(loop, store=store)
    return loop.output.resolve(store)


def assert_recovers_exchange(ex_params: dict) -> None:
    assert ex_params == pytest.approx(
        {"E0": E0, "J1(Mn1-Mn1)": J1, "J2(Mn1-Mn1)": J2, "J3(Mn1-Mn1)": 0.0}, abs=1e-6
    )


def test_prepare_candidates_finds_mesh_and_shell_steps(parent, model_enumerator):
    pool = prepare_candidates.original(parent, ModelExchangeMaker())

    assert pool.shell_steps == SHELL_STEPS
    assert len(pool.candidates) == len(make_orderings(parent))


def test_prepare_candidates_rejects_too_few_shell_steps(parent, monkeypatch):
    class FerromagnetOnly(ModelEnumerator):
        def __init__(self, structure: Structure, **_kwargs):
            self.ordered_structures = [make_ordering(parent, *ORDERINGS["fm"])]

    monkeypatch.setattr(exchange_jobs, "MagneticStructureEnumerator", FerromagnetOnly)

    with pytest.raises(ValueError, match="the loop needs two"):
        prepare_candidates.original(parent, ModelExchangeMaker())


@pytest.mark.parametrize(
    ("matrix", "divisions"),
    [
        ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], (2, 1, 1)),
        ([[1, 1, 0], [-1, 1, 0], [0, 0, 1]], (2, 2, 1)),
        ([[1, 1, 0], [0, 1, 1], [1, 0, 1]], (2, 2, 2)),
    ],
)
def test_required_divisions(matrix, divisions):
    assert required_divisions(np.array(matrix)) == divisions


def sign_rows(parent: Structure, orderings: list[Structure]) -> np.ndarray:
    """Return the design matrix of `orderings` at one shell, from their spin signs."""
    maker = ModelExchangeMaker()
    return design_matrix(parent, map_orderings(parent, orderings, maker), 1, maker)


def test_select_orderings_prefers_the_smaller_supercell(parent):
    a_afm_scaling, a_afm_sign = ORDERINGS["a_afm"]
    large_supercell = make_ordering(parent, (4, 1, 1), a_afm_sign)
    small_supercell = make_ordering(parent, a_afm_scaling, a_afm_sign)
    known = make_ordering(parent, *ORDERINGS["fm"])
    candidates = [large_supercell, small_supercell]
    rows = sign_rows(parent, [known, *candidates])

    selected, _remaining = select_orderings(
        parent, candidates, rows, 1, None, ModelExchangeMaker()
    )

    assert selected[0] is small_supercell


def test_select_orderings_starts_with_the_given_ordering(parent):
    candidates = make_orderings(parent)
    rows = sign_rows(parent, candidates)

    selected, _remaining = select_orderings(
        parent, candidates, rows, 0, len(candidates) - 1, ModelExchangeMaker()
    )

    assert selected[0] is candidates[-1]


@pytest.mark.parametrize(
    ("round_measures", "decision"),
    [
        ({"too_few_orderings": True}, "more_orderings"),
        ({"dropped": True}, "more_orderings"),
        ({"cross_validated_r_squared": 0.9}, "next_shell"),
        ({"exchange_shift": 3.0}, "next_shell"),
        ({"lowest_uncomputed": True}, "more_orderings"),
        ({}, "converged"),
    ],
)
def test_judge_round(round_measures, decision):
    converged = {
        "too_few_orderings": False,
        "dropped": False,
        "cross_validated_r_squared": 1.0,
        "exchange_shift": 0.0,
        "lowest_uncomputed": False,
    }
    measures = converged | round_measures

    assert judge_round(ModelExchangeMaker(), **measures) == decision


def test_shell_loop_converges_on_exact_energies(parent, memory_jobstore):
    fit = run_loop(parent, ModelExchangeMaker(), memory_jobstore)

    assert fit.stop_reason == "converged"
    assert fit.shells == SHELL_STEPS[-1]
    assert_recovers_exchange(fit.heisenberg_model.ex_params)
    assert fit.rounds[0].decision == "next_shell"
    assert fit.rounds[-1].decision == "converged"


def computed_statics(orderings: list[Structure]) -> list[TaskDoc]:
    """Return the static output of each ordering under the model energies."""
    return [
        TaskDoc(
            structure=ordering,
            output=OutputDoc(energy=model_energy(ordering), structure=ordering),
            dir_name="model",
            calcs_reversed=[],
        )
        for ordering in orderings
    ]


def test_round_with_undefined_r_squared_survives_orjson(parent, memory_jobstore):
    # Three orderings for E0, J1 and J2: each alone fixes a parameter.
    orderings = make_orderings(parent)
    computed, candidates = computed_statics(orderings[:3]), orderings[3:]
    pool = CandidatePool(
        candidates=candidates, parent_kpoint_mesh=MESH, shell_steps=SHELL_STEPS
    )
    loop = run_shell_round(
        ModelExchangeMaker(), parent, pool, candidates, [computed], [], step=1
    )

    run_locally(loop, store=memory_jobstore)
    first_round = loop.output.resolve(memory_jobstore).rounds[0]
    # jobflow-remote writes job inputs with orjson, which turns infinities into null.
    written = orjson.dumps(jsanitize(first_round, strict=True))
    reloaded = MontyDecoder().process_decoded(orjson.loads(written))

    assert first_round.cross_validated_r_squared is None
    assert reloaded == first_round


def test_queued_statics_start_after_a_failed_static(parent):
    orderings = make_orderings(parent)
    pool = CandidatePool(
        candidates=orderings, parent_kpoint_mesh=MESH, shell_steps=SHELL_STEPS
    )

    queued = queue_round(
        ModelExchangeMaker(), parent, pool, orderings[:2], orderings[2:], [], [], step=1
    )
    *statics, _check = queued.replace.jobs

    assert [static.config.on_missing_references for static in statics] == [
        OnMissing.NONE,
        OnMissing.NONE,
    ]


def test_shell_loop_moves_on_without_statics_if_none_are_needed(
    parent, memory_jobstore
):
    computed = computed_statics(make_orderings(parent))
    pool = CandidatePool(
        candidates=[], parent_kpoint_mesh=MESH, shell_steps=SHELL_STEPS
    )
    # All orderings are computed: J1 moves from step 1 to 2, and they resolve step 3.
    loop = run_shell_round(
        ModelExchangeMaker(), parent, pool, [], [computed], [], step=1
    )

    run_locally(loop, store=memory_jobstore)
    fit = loop.output.resolve(memory_jobstore)

    assert [round_.decision for round_ in fit.rounds] == ["next_shell", "converged"]
    assert fit.rounds[-1].added_atom_counts == []


def test_shell_loop_stops_model_limited_on_a_poor_fit(parent, memory_jobstore):
    maker = ModelExchangeMaker(static_maker=ModelStaticMaker(ferromagnetic_shift=0.05))

    with pytest.warns(UserWarning, match="model_limited"):
        fit = run_loop(parent, maker, memory_jobstore)

    assert fit.stop_reason == "model_limited"


def test_shell_loop_stops_at_the_budget(parent, memory_jobstore):
    with pytest.warns(UserWarning, match="budget_reached"):
        fit = run_loop(parent, ModelExchangeMaker(max_statics=7), memory_jobstore)

    assert fit.stop_reason == "budget_reached"
    assert len(fit.rounds) == 1


def test_shell_loop_fits_without_a_failed_static(parent, memory_jobstore):
    maker = ModelExchangeMaker(static_maker=ModelStaticMaker(failing_atom_count=4))

    fit = run_loop(parent, maker, memory_jobstore)

    assert all(4 not in round_.added_atom_counts for round_ in fit.rounds)
    assert_recovers_exchange(fit.heisenberg_model.ex_params)


def test_make_fits_exchange_on_the_parent(parent, model_enumerator):
    maker = ModelExchangeMaker()
    flow = maker.make(parent)

    response = run_locally(flow, create_folders=False, ensure_success=True)
    doc = response[flow.output.uuid][1].output

    assert isinstance(doc, ExchangeDocument)
    assert_recovers_exchange(doc.ex_params)
    assert doc.stop_reason == "converged"
    assert doc.loop_limits["max_statics"] == maker.max_statics
    assert doc.formula_pretty == "MnO"


def test_make_relaxes_ferromagnetic_before_the_fit(parent, model_enumerator):
    flow = ModelExchangeMaker(relax_maker=ModelRelaxMaker()).make(parent)
    relax = flow.jobs[0]

    response = run_locally(flow, create_folders=False, ensure_success=True)
    relaxed = response[relax.uuid][1].output.structure

    assert relaxed.site_properties["magmom"] == [MOMENT, 0.0]


def test_make_adds_the_critical_temperature(
    parent, model_enumerator, mock_vampire, tmp_path
):
    vampire_maker = VampireMaker()
    flow = ModelExchangeMaker(vampire_maker=vampire_maker).make(parent)

    response = run_locally(
        flow, root_dir=tmp_path, create_folders=True, ensure_success=True
    )
    doc = response[flow.output.uuid][1].output

    assert doc.critical_temperature == mock_vampire
    assert doc.vampire_settings == vampire_maker.scan_settings(doc.heisenberg_model)
    assert isinstance(doc.vampire_output, VampireOutput)


def test_stored_document_keeps_the_class_of_the_scan_and_its_settings(
    parent, model_enumerator, mock_vampire, tmp_path
):
    flow = ModelExchangeMaker(vampire_maker=VampireMaker()).make(parent)
    response = run_locally(
        flow, root_dir=tmp_path, create_folders=True, ensure_success=True
    )
    doc = response[flow.output.uuid][1].output

    stored = jsanitize(doc, strict=True, enum_values=True, allow_bson=True)

    assert stored["vampire_output"]["@class"] == "VampireOutput"
    assert stored["vampire_settings"]["@class"] == "MonteCarloSettings"


def test_scan_that_misses_the_transition_gives_no_critical_temperature():
    rising_specific_heat = [1.0, 1.5, 2.0, 2.5, 3.0]
    zeros = [0.0] * len(rising_specific_heat)
    scan = VampireOutput(
        temperature=[0, 10, 20, 30, 40],
        magnetisation=zeros,
        material_magnetisation=[zeros],
        susceptibility_components=[zeros, zeros, zeros],
        susceptibility=zeros,
        specific_heat=rising_specific_heat,
    )

    with pytest.warns(UserWarning, match="edge of the scan"):
        assert critical_temperature_or_none(scan) is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"default_magmoms": {"Fe": MOMENT}}, "no magnetic site"),
        ({"max_magnetic_sites": 0}, "more than max_magnetic_sites"),
    ],
)
def test_make_rejects_inputs_that_cannot_start_the_loop(parent, settings, message):
    with pytest.raises(ValueError, match=message):
        ModelExchangeMaker(**settings).make(parent)


def test_vasp_static_samples_the_parent_mesh_by_generating_vectors(parent):
    a_afm = make_ordering(parent, *ORDERINGS["a_afm"])
    kpoint_basis = np.array([[0.5, 0, 0], [0, 0.25, 0], [0, 0, 0.25]])

    static = ExchangeMaker().make_static(a_afm, kpoint_basis)

    kpoints = static.maker.input_set_generator.user_kpoints_settings
    assert kpoints.style == Kpoints.supported_modes.Reciprocal
    assert np.allclose(kpoints.kpts, kpoint_basis)
