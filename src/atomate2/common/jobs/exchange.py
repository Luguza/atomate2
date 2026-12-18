"""Jobs of the exchange flow: candidate orderings, the shell loop, the document."""

from __future__ import annotations

import math
import warnings
from fractions import Fraction
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from jobflow import Flow, OnMissing, Response, job
from pymatgen.analysis.magnetism.analyzer import (
    CollinearMagneticStructureAnalyzer,
    MagneticStructureEnumerator,
)
from pymatgen.analysis.magnetism.heisenberg import (
    HeisenbergMapper,
    MagneticOrdering,
    ParentCell,
)
from pymatgen.io.vasp.inputs import Kpoints

from atomate2.common.schemas.exchange import (
    CandidatePool,
    ExchangeDocument,
    ExchangeFit,
    ShellRound,
)

if TYPE_CHECKING:
    from emmet.core.tasks import TaskDoc
    from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
    from pymatgen.core.structure import Structure
    from pymatgen.io.vampire import MonteCarloSettings, VampireOutput

    from atomate2.common.flows.exchange import BaseExchangeMaker
    from atomate2.common.schemas.exchange import StepDecision, StopReason

    # One round's static outputs, as queue_round passes them; None for a failed one.
    BatchCalculations: TypeAlias = list[TaskDoc | None]

# Largest supercell, in parent cells, to enumerate; pymatgen keeps the orderings of
# the smaller cells anyway, so larger ones only cost enumeration time.
MAX_CELL_SIZE = 8

# The parent mesh may be this many times denser per axis than the density mesh, so
# more supercells fold it onto themselves.
MAX_MESH_FACTOR = 1.5
# A supercell matrix entry this close to an integer is one.
INTEGER_TOLERANCE = 1e-3

# Ridge on X^T X, so log det is finite before the orderings fix every J.
SELECTION_PRIOR = 1e-6
# A static's cost grows as (parent cells in its supercell) ** this: between 1 (FFTs at
# fixed k-point density) and 2 (orthogonalization); about 1.5 measured on 384 statics.
COST_EXPONENT = 1.5

# The fit leaves out an ordering with a moment beyond this factor of its sublattice's
# mean moment in the lowest ordering; a static whose moments drifted corrupts the fit.
MAX_MOMENT_RATIO = 1.15
# The standard error an exact fit's zero error counts as, in meV/muB^2, so that equal
# J's of two exact fits count as unchanged.
SMALLEST_STANDARD_ERROR = 1e-6


# --- Parent and candidates -----------------------------------------------------------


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


@job(name="prepare candidate orderings")
def prepare_candidates(parent: Structure, maker: BaseExchangeMaker) -> CandidatePool:
    """Enumerate the orderings of `parent`, fix the parent mesh and the shell steps.

    Keeps the orderings whose supercell the parent mesh fits. Raises ValueError if they
    resolve fewer than two shell steps, so a loop that cannot start costs no DFT.
    """
    magnetic_sites = check_magnetic_sites(
        parent, maker.default_magmoms, maker.max_magnetic_sites
    )
    # truncate_by_symmetry=False: low-symmetry orderings often separate J's that
    # symmetric ones cannot. One call over all cell sizes, so a strategy without
    # orderings in the smallest cell finds them in larger ones.
    cell_size = min(MAX_CELL_SIZE, maker.max_magnetic_sites // magnetic_sites)
    orderings = MagneticStructureEnumerator(
        parent,
        default_magmoms=maker.default_magmoms,
        automatic=True,
        truncate_by_symmetry=False,
        transformation_kwargs={"max_cell_size": cell_size},
    ).ordered_structures

    divisions = [required_divisions(supercell_matrix(o, parent)) for o in orderings]
    mesh = parent_kpoint_mesh(parent, divisions, maker.reciprocal_density)
    candidates = [
        ordering
        for ordering, needed in zip(orderings, divisions, strict=True)
        if all(size % need == 0 for size, need in zip(mesh, needed, strict=True))
    ]

    steps = shell_steps(parent, candidates, maker)
    if len(steps) < 2:
        raise ValueError(
            f"The {len(candidates)} candidate orderings resolve only the shell steps "
            f"{steps}; the loop needs two. Raise max_magnetic_sites or max_shells."
        )
    return CandidatePool(
        candidates=candidates, parent_kpoint_mesh=mesh, shell_steps=steps
    )


def shell_steps(
    parent: Structure, candidates: list[Structure], maker: BaseExchangeMaker
) -> list[int]:
    """Return the shell counts, up to max_shells, that add a J the candidates resolve.

    A shell count that adds no J gives the same model as the one before, so it is no
    step. The steps end before the first shell count the candidates cannot resolve.
    """
    orderings = map_orderings(parent, candidates, maker)
    steps: list[int] = []
    previous_parameters = 0
    for shells in range(1, maker.max_shells + 1):
        try:
            rows = design_matrix(parent, orderings, shells, maker)
        except ValueError:  # the parent has fewer bond lengths than shells
            break
        parameters = rows.shape[1]
        if parameters == previous_parameters:
            continue
        if np.linalg.matrix_rank(rows) < parameters:
            break
        steps.append(shells)
        previous_parameters = parameters
    return steps


# --- Parent k-point mesh: every static samples it in its own supercell --------------


def supercell_matrix(supercell: Structure, parent: Structure) -> np.ndarray:
    """Return the integer M with A_supercell = M A_parent (lattice vectors as rows)."""
    matrix = supercell.lattice.matrix @ np.linalg.inv(parent.lattice.matrix)
    rounded = np.rint(matrix)
    if np.abs(matrix - rounded).max() > INTEGER_TOLERANCE:
        raise ValueError(
            "The ordering's cell is not an integer supercell of the parent."
        )
    return rounded.astype(int)


def required_divisions(matrix: np.ndarray) -> tuple[int, ...]:
    """Return the smallest parent divisions N per axis with diag(N) M^-1 integer.

    The supercell's reciprocal vectors are the columns of M^-1 in the parent's
    fractional reciprocal coordinates; with that N they lie on the parent mesh.
    """
    determinant = round(abs(np.linalg.det(matrix)))
    scaled_inverse = np.rint(np.linalg.inv(matrix) * determinant).astype(int)
    return tuple(
        math.lcm(*(Fraction(int(entry), determinant).denominator for entry in row))
        for row in scaled_inverse
    )


def parent_kpoint_mesh(
    parent: Structure,
    divisions: list[tuple[int, ...]],
    reciprocal_density: float,
) -> tuple[int, ...]:
    """Return the parent mesh that the most supercells, by their `divisions`, fit.

    Per axis: from the density mesh at `reciprocal_density` up to MAX_MESH_FACTOR times
    it, the size that most supercells divide; the smallest of equals.
    """
    density_mesh = Kpoints.automatic_density_by_vol(
        parent, reciprocal_density, force_gamma=True
    ).kpts[0]

    def best_size(axis: int, smallest: int) -> int:
        def fitted(size: int) -> int:
            return sum(size % needed[axis] == 0 for needed in divisions)

        sizes = range(smallest, math.floor(MAX_MESH_FACTOR * smallest) + 1)
        return max(sizes, key=lambda size: (fitted(size), -size))

    return tuple(best_size(axis, int(size)) for axis, size in enumerate(density_mesh))


# --- Design matrix and selection -----------------------------------------------------


def parent_cell(parent: Structure, shells: int, maker: BaseExchangeMaker) -> ParentCell:
    """Return the parent cell of `parent` with the J's within `shells`."""
    analyzer = magnetic_analyzer(parent, maker.default_magmoms)
    species = {species.symbol for species in analyzer.types_of_magnetic_species}
    return ParentCell(parent, species, shells=shells, symprec=maker.heisenberg_symprec)


def map_orderings(
    parent: Structure, orderings: list[Structure], maker: BaseExchangeMaker
) -> list[MagneticOrdering]:
    """Return `orderings` mapped onto the parent cell of `parent`."""
    cell = parent_cell(parent, 0, maker)
    return [
        MagneticOrdering(ordering, cell, default_magmoms=maker.default_magmoms)
        for ordering in orderings
    ]


def design_matrix(
    parent: Structure,
    orderings: list[MagneticOrdering],
    shells: int,
    maker: BaseExchangeMaker,
) -> np.ndarray:
    """Return one design-matrix row per ordering: 1 for E0, then its spin signs per J.

    Every J within `shells` gets a column, shortest first, also those no ordering
    resolves yet. Signs, because the moments are unknown before the static.
    """
    cell = parent_cell(parent, shells, maker)
    return cell.design_matrix(orderings, signs_only=True)


def select_orderings(
    parent: Structure,
    candidates: list[Structure],
    rows: np.ndarray,
    known: int,
    first: int | None,
    maker: BaseExchangeMaker,
) -> tuple[list[Structure], list[Structure]]:
    """Pick the next batch from `candidates`; return it and the remaining candidates.

    `rows` is the design matrix of the `known` orderings, then of the candidates. The
    batch starts with candidate `first`, if given, and grows by greedy D-optimal
    design: each pick maximizes the gain in log det(X^T X) divided by its cost, the
    parent cells in its supercell to the COST_EXPONENT. It stops when the orderings
    reach orderings_per_parameter per parameter and can resolve every J, but a batch
    that is not empty holds at least one ordering per parameter.
    """
    known_rows, candidate_rows = np.split(rows, [known])
    parameters = rows.shape[1]
    unresolved = parameters - (np.linalg.matrix_rank(known_rows) if known else 0)
    missing = maker.orderings_per_parameter * parameters - known
    batch_size = max(missing, unresolved)
    costs = [(len(c) / len(parent)) ** COST_EXPONENT for c in candidates]

    selected = [first] if first is not None else []
    if selected or batch_size > 0:
        # Each round waits in the queue, so a round with few statics wastes time.
        batch_size = max(batch_size, parameters)
    remaining = [i for i in range(len(candidates)) if i not in selected]
    information = SELECTION_PRIOR * np.identity(parameters) + known_rows.T @ known_rows
    for i in selected:
        information += np.outer(candidate_rows[i], candidate_rows[i])
    while remaining and len(selected) < batch_size:
        # Adding the row x to the design matrix X turns A = X^T X into A + x^T x, and
        #   det(A + x^T x) = det(A) (1 + x A^-1 x^T).
        inverse_information = np.linalg.inv(information)
        scores = [
            np.log1p(candidate_rows[i] @ inverse_information @ candidate_rows[i])
            / costs[i]
            for i in remaining
        ]
        chosen = remaining.pop(int(np.argmax(scores)))
        selected.append(chosen)
        information += np.outer(candidate_rows[chosen], candidate_rows[chosen])

    return [candidates[i] for i in selected], [candidates[i] for i in remaining]


# --- The shell loop: one round of statics, then its check ----------------------------


@job(name="shell round")
def run_shell_round(
    maker: BaseExchangeMaker,
    parent: Structure,
    pool: CandidatePool,
    candidates: list[Structure],
    calculations: list[BatchCalculations],
    rounds: list[ShellRound],
    step: int,
) -> Response | ExchangeFit:
    """Check the fits at shell steps `step` - 1 and `step`; stop or queue a round.

    With no calculations yet, it only queues the first round. A failed static is
    left out of the fit.
    """
    shells, previous_shells = pool.shell_steps[step], pool.shell_steps[step - 1]
    mapped_candidates = map_orderings(parent, candidates, maker)
    if not calculations:
        rows = design_matrix(parent, mapped_candidates, shells, maker)
        batch, remaining = select_orderings(parent, candidates, rows, 0, None, maker)
        return queue_round(maker, parent, pool, batch, remaining, [], [], step)

    structures, energies = collect_orderings(calculations)
    previous = fit_exchange(
        structures, energies, parent, previous_shells, maker
    ).get_heisenberg_model()
    mapper = fit_exchange(structures, energies, parent, shells, maker)
    current = mapper.get_heisenberg_model()
    stable = mapper.orderings
    lowest = predicted_lowest_candidate(mapper, mapped_candidates)
    dropped = current.dropped_exchange
    fit_quality = current.cross_validated_r_squared
    shift = largest_exchange_shift(previous, current)
    needed = maker.orderings_per_parameter * (len(current.dists) + 1)
    decision = judge_round(
        maker,
        too_few_orderings=len(stable) < needed,
        dropped=bool(dropped),
        cross_validated_r_squared=fit_quality,
        exchange_shift=shift,
        lowest_uncomputed=lowest is not None,
    )
    rounds = [
        *rounds,
        ShellRound(
            shells=shells,
            added_atom_counts=[len(t.structure) for t in calculations[-1] if t],
            stable_orderings=len(stable),
            dropped_exchange=dropped,
            # None for -inf, which jobflow-remote would pass to the next job as null.
            cross_validated_r_squared=(
                fit_quality if math.isfinite(fit_quality) else None
            ),
            exchange_shift=shift,
            decision=decision,
        ),
    ]

    # Stopping early keeps the fit at `shells`, or the one before if it dropped a J.
    final, final_shells = (previous, previous_shells) if dropped else (current, shells)
    if decision == "converged":
        return stop_loop(current, shells, rounds, "converged")
    if decision == "next_shell":
        if step + 1 == len(pool.shell_steps):
            poor_fit = fit_quality < maker.min_cross_validated_r_squared
            reason = "model_limited" if poor_fit else "shells_exhausted"
            return stop_loop(current, shells, rounds, reason)
        step += 1

    # Empty after "next_shell" if the orderings so far already resolve the next step.
    rows = design_matrix(
        parent, [*stable, *mapped_candidates], pool.shell_steps[step], maker
    )
    batch, remaining = select_orderings(
        parent, candidates, rows, len(stable), lowest, maker
    )
    if not batch and decision == "more_orderings":
        return stop_loop(final, final_shells, rounds, "candidates_exhausted")
    if sum(map(len, calculations)) + len(batch) > maker.max_statics:
        return stop_loop(final, final_shells, rounds, "budget_reached")
    return queue_round(
        maker, parent, pool, batch, remaining, calculations, rounds, step
    )


def judge_round(
    maker: BaseExchangeMaker,
    too_few_orderings: bool,
    dropped: bool,
    cross_validated_r_squared: float,
    exchange_shift: float,
    lowest_uncomputed: bool,
) -> StepDecision:
    """Decide how the loop goes on after a round.

    More orderings while the stable orderings are too few or cannot separate every J;
    the next shell while the fit is poor or the J's moved; more orderings while the
    model's predicted lowest ordering is not computed; else converged.
    """
    if too_few_orderings or dropped:
        return "more_orderings"
    poor_fit = cross_validated_r_squared < maker.min_cross_validated_r_squared
    if poor_fit or exchange_shift > maker.max_exchange_shift:
        return "next_shell"
    return "more_orderings" if lowest_uncomputed else "converged"


def queue_round(
    maker: BaseExchangeMaker,
    parent: Structure,
    pool: CandidatePool,
    batch: list[Structure],
    remaining: list[Structure],
    calculations: list[BatchCalculations],
    rounds: list[ShellRound],
    step: int,
) -> Response:
    """Return a Response that replaces this job with the batch's statics and a check.

    Each static samples the parent mesh in its own supercell.
    """
    statics = []
    for number, ordering in enumerate(batch, start=1):
        # Row i: the parent's b_i / mesh_i in the supercell's reciprocal basis, which
        # is column i of M divided by mesh_i.
        kpoint_basis = (supercell_matrix(ordering, parent) / pool.parent_kpoint_mesh).T
        static = maker.make_static(ordering, kpoint_basis)
        static.append_name(f" {number}/{len(batch)} (round {len(rounds) + 1})")
        # In jobflow-remote a static also waits for the replaced job's parents, which
        # include the last round's statics: let it start if one of them failed.
        static.config.on_missing_references = OnMissing.NONE
        statics.append(static)
    check = run_shell_round(
        maker,
        parent,
        pool,
        remaining,
        [*calculations, [static.output for static in statics]],
        rounds,
        step,
    )
    # A failed static then resolves to None instead of stopping the flow.
    check.config.on_missing_references = OnMissing.NONE
    return Response(replace=Flow([*statics, check], output=check.output))


def collect_orderings(
    calculations: list[BatchCalculations],
) -> tuple[list[Structure], list[float]]:
    """Return the output structures, with their moments, and their total energies.

    Fitted on the output moments, a static that flipped spins or lost moment counts
    as the state it converged to. A failed static, resolved to None, is left out.
    """
    tasks = [task for batch in calculations for task in batch if task is not None]
    return [task.structure for task in tasks], [task.output.energy for task in tasks]


def stop_loop(
    model: HeisenbergModel, shells: int, rounds: list[ShellRound], reason: StopReason
) -> ExchangeFit:
    """Return `model`, fitted with `shells`, as the result; warn unless converged."""
    if reason != "converged":
        warnings.warn(
            f"The exchange loop stopped unconverged ({reason}). Raise max_statics, "
            "max_shells or max_magnetic_sites; if model_limited, the magnetism may "
            "not be Heisenberg-like.",
            stacklevel=2,
        )
    return ExchangeFit(
        heisenberg_model=model,
        shells=shells,
        rounds=rounds,
        stop_reason=reason,
    )


# --- Fitting and its measures --------------------------------------------------------


def fit_exchange(
    structures: list[Structure],
    energies: list[float],
    parent: Structure,
    shells: int,
    maker: BaseExchangeMaker,
) -> HeisenbergMapper:
    """Return the Heisenberg mapper with `shells` of the stable orderings."""
    with warnings.catch_warnings():
        # The loop reads a dropped J from the model's dropped_exchange.
        warnings.filterwarnings("ignore", "The orderings cannot separate")
        return HeisenbergMapper(
            structures,
            energies,
            parent,
            shells=shells,
            symprec=maker.heisenberg_symprec,
            default_magmoms=maker.default_magmoms,
            max_moment_ratio=MAX_MOMENT_RATIO,
        )


def largest_exchange_shift(
    previous: HeisenbergModel, current: HeisenbergModel
) -> float:
    """Return the largest change of a J from `previous` to `current`, in errors.

    Each change is divided by both fits' standard errors combined; a J that `previous`
    lacks counts as 0 there. J's are matched by sublattices and bond length, since
    their numbers can change with the shell count.
    """

    def by_bond(
        model: HeisenbergModel,
    ) -> dict[tuple[tuple[int, int], float], tuple[float, float]]:
        sublattices_of = {
            label: pair
            for pair, labels in model.interactions.items()
            for label in labels
        }
        return {
            (sublattices_of[label], round(model.dists[label], 3)): (
                model.ex_params[label],
                max(error, SMALLEST_STANDARD_ERROR),
            )
            for label, error in model.exchange_standard_errors.items()
        }

    before = by_bond(previous)
    shifts = []
    for bond, (value, error) in by_bond(current).items():
        value_before, error_before = before.get(bond, (0.0, 0.0))
        shifts.append(abs(value - value_before) / math.hypot(error, error_before))
    return max(shifts)


def predicted_lowest_candidate(
    mapper: HeisenbergMapper, candidates: list[MagneticOrdering]
) -> int | None:
    """Return the index of the candidate `mapper` predicts lowest of all, if any.

    Fitted and candidate orderings are predicted alike, from their spin signs and the
    RMS moment of the lowest fitted ordering, so the comparison does not depend on how
    the moments changed in the statics.
    """
    computed = mapper.orderings
    lowest_index = int(np.argmin(mapper.energies_per_magnetic_ion))
    lowest_moments = mapper.magnetic_structures[lowest_index].site_properties["magmom"]
    moment = float(np.sqrt(np.mean(np.square(lowest_moments))))
    predicted = mapper.predicted_energies_per_magnetic_ion(
        [*computed, *candidates], moment
    )
    lowest = int(np.argmin(predicted))
    return lowest - len(computed) if lowest >= len(computed) else None


# --- Document ------------------------------------------------------------------------


@job(name="build exchange doc")
def build_exchange_doc(
    fit: ExchangeFit,
    pool: CandidatePool,
    parent_structure: Structure,
    loop_limits: dict[str, float],
    vampire_output: VampireOutput | None = None,
    vampire_settings: MonteCarloSettings | None = None,
) -> ExchangeDocument:
    """Return the ExchangeDocument of `fit`; see ExchangeDocument.from_fit."""
    return ExchangeDocument.from_fit(
        fit,
        pool=pool,
        parent_structure=parent_structure,
        loop_limits=loop_limits,
        vampire_output=vampire_output,
        vampire_settings=vampire_settings,
    )
