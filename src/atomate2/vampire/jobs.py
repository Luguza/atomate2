"""Job that runs a VAMPIRE Curie-temperature scan on a fitted Heisenberg model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from jobflow import Maker, job
from pymatgen.io.vampire import MonteCarloSettings, VampireInput, VampireOutput

from atomate2.vampire.run import run_vampire

if TYPE_CHECKING:
    from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel


@dataclass
class VampireMaker(Maker):
    """Maker of a VAMPIRE Monte Carlo temperature scan on a fitted Heisenberg model.

    Parameters
    ----------
    name : str
        Name of the jobs produced by this Maker.
    settings : MonteCarloSettings
        Box size, Monte Carlo steps and temperature range of the scan.
    """

    name: str = "run vampire"
    settings: MonteCarloSettings = field(default_factory=MonteCarloSettings)

    @job
    def make(self, heisenberg_model: HeisenbergModel) -> VampireOutput:
        """Run VAMPIRE on `heisenberg_model` and return its temperature scan.

        The simulation cell is the magnetic-only cell of the lowest-energy ordering.
        """
        vampire_input = VampireInput.from_exchange_graph(
            heisenberg_model.magnetic_structures[0],
            heisenberg_model.sublattice_ids[0],
            heisenberg_model.igraph,
            self.settings,
        )
        vampire_input.write_input(".")
        run_vampire()
        return VampireOutput.from_file()
