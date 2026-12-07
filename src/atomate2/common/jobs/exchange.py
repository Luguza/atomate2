"""Jobs of the exchange flow: candidates, the selecting and fitting loop, the doc."""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from jobflow import Flow, Maker, OnMissing, Response, job
from pymatgen.analysis.magnetism.analyzer import (
    CollinearMagneticStructureAnalyzer,
    MagneticStructureEnumerator,
)
from pymatgen.analysis.magnetism.heisenberg import (
    ComputedOrdering,
    HeisenbergMapper,
    ParentCell,
)
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from atomate2.common.jobs.magnetism import run_ordering_calculations
from atomate2.common.schemas.exchange import (
    ExchangeDocument,
    ExchangeFit,
    ExchangeRound,
)

if TYPE_CHECKING:
    from emmet.core.tasks import TaskDoc
    from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
    from pymatgen.core.structure import Structure
    from pymatgen.io.vampire import MonteCarloSettings, VampireOutput

    from atomate2.common.schemas.exchange import StopReason

    # One round's static calculations, as run_ordering_calculations outputs them;
    # the task is None for a failed static.
    RoundCalculations: TypeAlias = list[tuple[TaskDoc | None, dict, str]]

# Limits of the loop; every ExchangeDocument records them in loop_limits.
# Largest supercell, in parent cells, to enumerate; pymatgen keeps the orderings of
# the smaller cells anyway, so larger ones only cost enumeration time.
MAX_CELL_SIZE = 8
# A round selects up to this many orderings per fitted parameter (E0 and the J's).
ORDERINGS_PER_PARAMETER = 2
# HeisenbergMapper needs energy differences, so at least two orderings.
MIN_ORDERINGS_TO_FIT = 2

# Ridge on X^T X, so log det is finite before the orderings fix every J.
SELECTION_PRIOR = 1e-6
# A static's cost grows as (parent cells in its supercell) ** this: between 1 (FFTs at
# fixed k-point density) and 2 (orthogonalization); about 1.5 measured on 384 statics.
COST_EXPONENT = 1.5
# Loose enough to undo the small distortion an ordered phase leaves in the geometry.
PARENT_SYMPREC = 0.1  # Angstrom


@job(name="symmetrize to paramagnetic parent")
def symmetrize_to_paramagnetic_parent(structure: Structure) -> Structure:
    """Return `structure` without moments, symmetrized to its paramagnetic cell.

    Experimental and relaxed geometries often keep a small distortion of the ordered
    phase, which would split the magnetic sublattices and change the targeted J's.
    """
    structure = structure.copy()
    # Moments, as site property or species spin, would lower the symmetry.
    if "magmom" in structure.site_properties:
        structure.remove_site_property("magmom")
    structure.remove_spin()
    analyzer = SpacegroupAnalyzer(structure, symprec=PARENT_SYMPREC)
    return analyzer.get_primitive_standard_structure()


def magnetic_analyzer(
    structure: Structure, default_magmoms: dict[str, float] | None
) -> CollinearMagneticStructureAnalyzer:
    """Return an analyzer of primitive `structure`, moments set by `default_magmoms`."""
    # By keyword: the second positional argument is overwrite_magmom_mode.
    return CollinearMagneticStructureAnalyzer(
        structure, overwrite_magmom_mode="replace_all", default_magmoms=default_magmoms
    )


def check_magnetic_sites(
    structure: Structure,
    default_magmoms: dict[str, float] | None,
    max_magnetic_sites: int,
) -> int:
    """Return the magnetic sites of the primitive `structure`, if it can be enumerated.

    Raises ValueError if it has none, or more than `max_magnetic_sites`.
    """
    magnetic_sites = magnetic_analyzer(
        structure, default_magmoms
    ).number_of_magnetic_sites
    if magnetic_sites == 0:
        raise ValueError(
            f"{structure.reduced_formula} has no magnetic site under default_magmoms."
        )
    if magnetic_sites > max_magnetic_sites:
        raise ValueError(
            f"The primitive cell of {structure.reduced_formula} has {magnetic_sites} "
            f"magnetic sites, more than max_magnetic_sites={max_magnetic_sites}, so "
            "not even its own orderings are enumerated. Raise max_magnetic_sites."
        )
    return magnetic_sites


def design_matrix(
    structure: Structure,
    orderings: list[Structure],
    heisenberg_settings: dict[str, float],
    default_magmoms: dict[str, float] | None,
) -> np.ndarray:
    """Return one design-matrix row per ordering: 1 for E0, then its spin signs per J.

    Every J the settings target gets a column, shortest first, also those no ordering
    resolves yet. Signs, because the moments are unknown before the static.
    """
    magnetic_species = {
        species.symbol
        for species in magnetic_analyzer(
            structure, default_magmoms
        ).types_of_magnetic_species
    }
    parent = ParentCell(structure, magnetic_species, **heisenberg_settings)

    rows = []
    for ordering in orderings:
        # The energy is unused: only the spin products are read.
        computed = ComputedOrdering(
            ordering, 0.0, parent, default_magmoms=default_magmoms
        )
        rows.append([1.0, *computed.spin_products(signs_only=True).values()])
    return np.array(rows)


@job(name="enumerate candidate orderings")
def enumerate_candidates(
    structure: Structure,
    heisenberg_settings: dict[str, float],
    default_magmoms: dict[str, float] | None,
    max_magnetic_sites: int,
) -> list[Structure]:
    """Return every ordering of `structure` in supercells of up to `max_magnetic_sites`.

    The cap is on magnetic sites, not volume: the number of orderings grows about
    exponentially with them. Raises ValueError if the orderings cannot resolve
    every J the settings target, so a loop that cannot converge costs no DFT.
    """
    magnetic_sites = check_magnetic_sites(
        structure, default_magmoms, max_magnetic_sites
    )

    # truncate_by_symmetry=False: low-symmetry orderings often separate J's that
    # symmetric ones cannot. One call over all cell sizes, so a strategy without
    # orderings in the smallest cell finds them in larger ones.
    enumerator = MagneticStructureEnumerator(
        structure,
        default_magmoms=default_magmoms,
        automatic=True,
        truncate_by_symmetry=False,
        transformation_kwargs={
            "max_cell_size": min(MAX_CELL_SIZE, max_magnetic_sites // magnetic_sites)
        },
    )

    rows = design_matrix(
        structure, enumerator.ordered_structures, heisenberg_settings, default_magmoms
    )
    fixable_parameters = np.linalg.matrix_rank(rows)
    num_parameters = rows.shape[1]
    if fixable_parameters < num_parameters:
        raise ValueError(
            f"The {len(rows)} candidate orderings can fix only {fixable_parameters} "
            f"of the {num_parameters} parameters (E0 and the J's within the cutoff), "
            "so the loop cannot converge. Lower the cutoff in heisenberg_settings or "
            "raise max_magnetic_sites."
        )
    return enumerator.ordered_structures


def collect_orderings(
    calculations: list[RoundCalculations],
) -> tuple[list[Structure], list[float]]:
    """Return the output structures, with their moments, and their total energies.

    Fitted on the output moments, a static that flipped spins or lost moment counts
    as the state it converged to. A failed static, resolved to None, is left out.
    """
    tasks = [
        task
        for round_tasks in calculations
        for task, _metadata, _uuid in round_tasks
        if task is not None
    ]
    return [task.structure for task in tasks], [task.output.energy for task in tasks]


def leave_one_out_error_stalled(rounds: list[ExchangeRound]) -> bool:
    """Return whether the last round failed to lower a finite leave-one-out error."""
    if len(rounds) < 2:
        return False
    previous = rounds[-2].leave_one_out_error
    latest = rounds[-1].leave_one_out_error
    return math.isfinite(previous) and latest >= previous


def stop_unconverged(
    model: HeisenbergModel,
    rounds: list[ExchangeRound],
    stop_reason: StopReason,
    leave_one_out_tolerance: float,
) -> ExchangeFit:
    """Warn that `model` missed the tolerance and return it as the final fit."""
    warnings.warn(
        f"The J's did not converge ({stop_reason}): the leave-one-out error is "
        f"{model.leave_one_out_error:.3g} meV per magnetic ion, above "
        f"leave_one_out_tolerance={leave_one_out_tolerance}. If the DFT noise is "
        "near the tolerance, raise leave_one_out_tolerance; if exchange beyond "
        "the cutoff may matter, rerun with a larger cutoff in heisenberg_settings; "
        "if the candidates ran out, raise max_magnetic_sites.",
        stacklevel=3,
    )
    return ExchangeFit(heisenberg_model=model, rounds=rounds, stop_reason=stop_reason)


def select_orderings(
    structure: Structure,
    candidates: list[Structure],
    known_structures: list[Structure],
    heisenberg_settings: dict[str, float],
    default_magmoms: dict[str, float] | None,
) -> tuple[list[Structure], list[Structure]]:
    """Pick the candidates that add the most information per compute cost to the fit.

    Greedy D-optimal design: each pick maximizes the gain in log det(X^T X) divided
    by its cost, the parent cells in its supercell to the COST_EXPONENT. Returns the
    selected and the remaining candidates.
    """
    rows = design_matrix(
        structure,
        [*known_structures, *candidates],
        heisenberg_settings,
        default_magmoms,
    )
    known_rows, candidate_rows = np.split(rows, [len(known_structures)])
    num_parameters = rows.shape[1]
    information = known_rows.T @ known_rows + SELECTION_PRIOR * np.identity(
        num_parameters
    )
    costs = [
        (len(candidate) / len(structure)) ** COST_EXPONENT for candidate in candidates
    ]

    remaining = list(range(len(candidates)))
    selected: list[int] = []
    while remaining and len(selected) < ORDERINGS_PER_PARAMETER * num_parameters:
        # X: design matrix of the orderings so far, known and picked, one row each;
        # A = `information` = X^T X plus the prior. x: the row of one candidate.
        # X^T X is the sum of r^T r over the rows r of X, so adding x as a row of X
        # turns A into A + x^T x, and
        #   det(A + x^T x) = det(A) det(I + A^-1 x^T x) = det(A) (1 + x A^-1 x^T).
        inverse_information = np.linalg.inv(information)
        scores = [
            np.log1p(candidate_rows[i] @ inverse_information @ candidate_rows[i])
            / costs[i]
            for i in remaining
        ]
        best = int(np.argmax(scores))
        chosen = remaining.pop(best)
        selected.append(chosen)
        information += np.outer(candidate_rows[chosen], candidate_rows[chosen])

    return [candidates[i] for i in selected], [candidates[i] for i in remaining]


@job(name="exchange round")
def run_exchange_round(
    structure: Structure,
    static_maker: Maker,
    heisenberg_settings: dict[str, float],
    default_magmoms: dict[str, float] | None,
    leave_one_out_tolerance: float,
    max_rounds: int,
    candidates: list[Structure],
    calculations: list[RoundCalculations],
    rounds: list[ExchangeRound],
) -> Response | ExchangeFit:
    """Fit the orderings so far on `structure`; return the fit or queue a new round.

    Stops unconverged after `max_rounds` rounds. A failed static of a round is left
    out of the fit.
    """
    known_structures: list[Structure] = []
    model: HeisenbergModel | None = None
    if calculations:
        known_structures, energies = collect_orderings(calculations)
        if len(known_structures) < MIN_ORDERINGS_TO_FIT:
            raise ValueError(
                f"Only {len(known_structures)} static(s) succeeded, too few to fit "
                "the exchange; see the failed statics of this flow."
            )
        mapper = HeisenbergMapper(
            known_structures,
            energies,
            structure,
            default_magmoms=default_magmoms,
            **heisenberg_settings,
        )
        model = mapper.get_heisenberg_model()
        added_atom_counts = [
            len(task.structure)
            for task, _metadata, _uuid in calculations[-1]
            if task is not None
        ]
        rounds = [*rounds, ExchangeRound.from_model(model, added_atom_counts)]

        # pymatgen drops a J the orderings cannot separate with only a warning, and
        # the fit of the remaining J's can still meet the tolerance.
        every_target_resolved = set(mapper.dists) <= set(mapper.ex_mat.columns)
        if (
            every_target_resolved
            and model.leave_one_out_error <= leave_one_out_tolerance
        ):
            return ExchangeFit(
                heisenberg_model=model, rounds=rounds, stop_reason="converged"
            )
        if leave_one_out_error_stalled(rounds):
            return stop_unconverged(model, rounds, "stalled", leave_one_out_tolerance)
        if len(rounds) >= max_rounds:
            return stop_unconverged(
                model, rounds, "max_rounds", leave_one_out_tolerance
            )

    selected, remaining = select_orderings(
        structure, candidates, known_structures, heisenberg_settings, default_magmoms
    )
    if not selected:
        if model is None:
            raise ValueError("No candidate ordering to start the loop with.")
        return stop_unconverged(
            model, rounds, "candidates_exhausted", leave_one_out_tolerance
        )

    # DECISION 4: commensurate k-point meshes per supercell plug in here, on the
    # static inputs of each ordering.
    round_number = len(rounds) + 1
    job_labels = [f"round {round_number}"] * len(selected)
    statics_job = run_ordering_calculations(
        (selected, job_labels), static_maker, relax_maker=None
    )
    next_round_job = run_exchange_round(
        structure,
        static_maker,
        heisenberg_settings,
        default_magmoms,
        leave_one_out_tolerance,
        max_rounds,
        candidates=remaining,
        calculations=[*calculations, statics_job.output],
        rounds=rounds,
    )
    # A failed static then resolves to None instead of stopping the flow.
    next_round_job.config.on_missing_references = OnMissing.NONE
    return Response(
        replace=Flow([statics_job, next_round_job], output=next_round_job.output)
    )


@job(name="build exchange doc")
def build_exchange_doc(
    fit: ExchangeFit,
    parent_structure: Structure,
    loop_limits: dict[str, float],
    vampire_output: VampireOutput | None = None,
    vampire_settings: MonteCarloSettings | None = None,
) -> ExchangeDocument:
    """Return the ExchangeDocument of `fit`; see ExchangeDocument.from_fit."""
    return ExchangeDocument.from_fit(
        fit,
        parent_structure=parent_structure,
        loop_limits=loop_limits,
        vampire_output=vampire_output,
        vampire_settings=vampire_settings,
    )
