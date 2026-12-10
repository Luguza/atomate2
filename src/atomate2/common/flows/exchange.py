"""Flow that fits magnetic exchange parameters from its own static calculations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jobflow import Flow, Maker, job
from pymatgen.analysis.magnetism.heisenberg import DEFAULT_SYMPREC, paramagnetic_parent

from atomate2.common.jobs.exchange import (
    MAX_CELL_SIZE,
    MAX_MOMENT_RATIO,
    build_exchange_doc,
    check_magnetic_sites,
    magnetic_analyzer,
    prepare_candidates,
    run_shell_round,
)

if TYPE_CHECKING:
    import numpy as np
    from jobflow import Job
    from pymatgen.core.structure import Structure

    from atomate2.vampire.jobs import VampireMaker


__all__ = ["BaseExchangeMaker"]


@dataclass
class BaseExchangeMaker(Maker, ABC):
    """Maker to fit Heisenberg exchange parameters on one fixed geometry.

    The flow enumerates the magnetic orderings of the paramagnetic parent cell in
    supercells of up to ``max_magnetic_sites`` and fits a classical Heisenberg
    Hamiltonian to their static energies with pymatgen's ``HeisenbergMapper``. It
    loops over shell steps, the shell counts that add a J. Each round computes the
    orderings (D-optimal per compute cost) that resolve its step k with
    ``orderings_per_parameter`` per parameter, starting with the model's predicted
    lowest ordering, and fits steps k-1 and k on the stable orderings, those whose
    moments stayed near the lowest ordering's.

    The loop stops converged at step k when the fit resolves every J, its
    cross-validated R^2 reaches ``min_cross_validated_r_squared``, no J moved from
    step k-1 by more than ``max_exchange_shift`` standard errors (a new J counts as
    0 there), and the predicted lowest ordering has been computed. A poor fit or a
    moved J sends the loop to the next step; a dropped J or too few stable orderings
    get more orderings at the same step. The output document records every round and
    why the loop ended.

    Every static samples the same k-points: one Gamma-centred mesh of the parent
    cell, which every candidate's supercell folds onto itself, so the energy
    differences carry no k-point sampling error from the cell sizes. Subclasses write
    the mesh into the static's input in ``make_static``.

    Originally implemented in atomate (v1) for VASP as the ``ExchangeWF``.

    Parameters
    ----------
    name : str
        Name of the flows produced by this Maker.
    relax_maker : Maker | None
        If given, relaxes the input structure first, ferromagnetic with
        ``default_magmoms``; the fit then uses the relaxed geometry. If None, it
        uses the input structure. Either is symmetrized to its paramagnetic space
        group first, by pymatgen's ``paramagnetic_parent``, which removes small
        distortions of the ordered phase.
    default_magmoms : dict[str, float] | None
        Initial moments (muB) of the elements that can carry a moment. If None,
        pymatgen's ``default_magmoms.yaml`` is used.
    heisenberg_symprec : float
        Symmetry tolerance (Angstrom) of pymatgen's ParentCell for the sublattices,
        the J's and the shell lengths.
    max_magnetic_sites : int
        Most magnetic sites a supercell may hold for its orderings to be enumerated.
        The number of orderings grows about exponentially with it.
    max_shells : int
        Largest shell count the loop may reach.
    max_statics : int
        Most statics per material; the loop stops when the next round would exceed it.
    orderings_per_parameter : int
        Stable orderings per fitted parameter (E0 and the J's) a round's fit needs.
    min_cross_validated_r_squared : float
        Smallest cross-validated R^2 of a converged fit.
    max_exchange_shift : float
        Largest change of a J between steps k-1 and k, in combined standard errors,
        of a converged fit.
    reciprocal_density : float
        K-points per A^-3 of the parent's reciprocal volume: the sparsest parent mesh
        the flow chooses.
    vampire_maker : VampireMaker | None
        If given, runs a VAMPIRE Monte Carlo temperature scan on the final model for
        the critical temperature.
    """

    name: str = "exchange"
    relax_maker: Maker | None = None
    default_magmoms: dict[str, float] | None = None
    heisenberg_symprec: float = DEFAULT_SYMPREC
    max_magnetic_sites: int = 16
    max_shells: int = 6
    max_statics: int = 60
    orderings_per_parameter: int = 2
    # Clean benchmark fits reach 0.99; FeSn, a poor fit, 0.90.
    min_cross_validated_r_squared: float = 0.95
    max_exchange_shift: float = 2.0
    # atomate2's VASP default for non-metals.
    reciprocal_density: float = 64
    vampire_maker: VampireMaker | None = None

    def make(self, structure: Structure) -> Flow:
        """Return a flow that fits exchange parameters on `structure`."""
        # The parent below is only a job reference, so check the input now.
        check_magnetic_sites(structure, self.default_magmoms, self.max_magnetic_sites)
        jobs: list[Job | Flow] = []

        geometry = structure
        if self.relax_maker is not None:
            # Ferromagnetic order keeps the paramagnetic space group, so the relaxed
            # geometry has no ordered-phase distortion.
            ferromagnetic = magnetic_analyzer(structure, self.default_magmoms).structure
            relax = self.relax_maker.make(ferromagnetic)
            jobs.append(relax)
            geometry = relax.output.structure
        # Undoes the small distortion of the ordered phase that experimental and
        # relaxed geometries keep; it would split the sublattices and change the J's.
        parent = job(paramagnetic_parent, name="symmetrize to paramagnetic parent")(
            geometry
        )
        pool = prepare_candidates(parent.output, self)
        # Replaces itself round by round, so its output is the final ExchangeFit.
        fit = run_shell_round(
            self, parent.output, pool.output, pool.output.candidates, [], [], step=1
        )
        jobs += [parent, pool, fit]

        vampire_output = vampire_settings = None
        if self.vampire_maker is not None:
            vampire = self.vampire_maker.make(fit.output.heisenberg_model)
            jobs.append(vampire)
            vampire_output, vampire_settings = (
                vampire.output,
                self.vampire_maker.settings,
            )

        doc = build_exchange_doc(
            fit.output,
            pool=pool.output,
            parent_structure=parent.output,
            loop_limits={
                "max_magnetic_sites": self.max_magnetic_sites,
                "max_shells": self.max_shells,
                "max_statics": self.max_statics,
                "orderings_per_parameter": self.orderings_per_parameter,
                "min_cross_validated_r_squared": self.min_cross_validated_r_squared,
                "max_exchange_shift": self.max_exchange_shift,
                "max_cell_size": MAX_CELL_SIZE,
                "max_moment_ratio": MAX_MOMENT_RATIO,
            },
            vampire_output=vampire_output,
            vampire_settings=vampire_settings,
        )
        jobs.append(doc)
        return Flow(
            jobs,
            output=doc.output,
            name=f"{self.name} ({structure.composition.reduced_formula})",
        )

    @abstractmethod
    def make_static(self, ordering: Structure, kpoint_basis: np.ndarray) -> Job:
        """Return the static of `ordering` on the k-mesh spanned by `kpoint_basis`.

        `kpoint_basis` holds one generating vector per row, in fractional
        coordinates of the ordering's reciprocal lattice.
        """
