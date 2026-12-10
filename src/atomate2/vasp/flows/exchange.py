"""Flow that fits magnetic exchange parameters from VASP static calculations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pymatgen.io.vasp.inputs import Kpoints

from atomate2.common.flows.exchange import BaseExchangeMaker
from atomate2.vasp.jobs.core import StaticMaker
from atomate2.vasp.powerups import update_user_kpoints_settings
from atomate2.vasp.sets.core import StaticSetGenerator

if TYPE_CHECKING:
    import numpy as np
    from jobflow import Job
    from pymatgen.core.structure import Structure

    from atomate2.vasp.jobs.base import BaseVaspMaker


__all__ = ["ExchangeMaker"]


@dataclass
class ExchangeMaker(BaseExchangeMaker):
    """Maker to fit Heisenberg exchange parameters on one fixed geometry with VASP.

    See ``BaseExchangeMaker`` for the workflow. Each static's KPOINTS gives the
    parent mesh's generating vectors in the ordering's reciprocal lattice, so VASP
    samples the parent's k-points and still reduces them by symmetry.

    Parameters
    ----------
    static_maker : BaseVaspMaker
        Maker for the static calculation of each ordering; its KPOINTS settings are
        replaced per ordering.
    """

    # Tight SCF: the J's come from energy differences of a few meV per magnetic ion.
    static_maker: BaseVaspMaker = field(
        default_factory=lambda: StaticMaker(
            input_set_generator=StaticSetGenerator(user_incar_settings={"EDIFF": 1e-7})
        )
    )

    def make_static(self, ordering: Structure, kpoint_basis: np.ndarray) -> Job:
        """Return the VASP static of `ordering` on the mesh of `kpoint_basis`."""
        # VASP reads generating vectors as an automatic mesh. pymatgen-core keeps
        # ISMEAR = -5 for them only with the fix of pymatgen-core #343 (PR #344).
        kpoints = Kpoints(
            comment="parent mesh as generating vectors",
            num_kpts=0,
            style=Kpoints.supported_modes.Reciprocal,
            kpts=[tuple(vector) for vector in kpoint_basis],
        )
        return update_user_kpoints_settings(self.static_maker, kpoints).make(ordering)
