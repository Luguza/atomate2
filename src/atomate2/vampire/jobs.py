"""Job that runs a VAMPIRE Curie-temperature scan on a fitted Heisenberg model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from jobflow import Maker, job
from pymatgen.io.vampire import MonteCarloSettings, VampireInput, VampireOutput

from atomate2.vampire.run import run_vampire
from atomate2.vampire.schemas import VampireTaskDocument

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
        Box size and Monte Carlo steps of the scan; also its temperature range if
        max_temperature_per_mean_field_tc is None.
    max_temperature_per_mean_field_tc : float | None
        If set, the scan ends at this multiple of the model's mean-field critical
        temperature, which overestimates the Monte Carlo one, and replaces the
        temperature range of `settings`.
    total_steps : int
        Temperatures of a scan whose range follows the mean-field critical
        temperature, evenly spaced from one step above 0 K.
    """

    name: str = "run vampire"
    settings: MonteCarloSettings = field(default_factory=MonteCarloSettings)
    max_temperature_per_mean_field_tc: float | None = 1.25
    total_steps: int = 100

    @job
    def make(self, heisenberg_model: HeisenbergModel) -> VampireTaskDocument:
        """Run VAMPIRE on `heisenberg_model`; return the scan and its settings.

        The simulation cell is the magnetic-only cell of the lowest-energy ordering.
        """
        settings = self.scan_settings(heisenberg_model)
        vampire_input = VampireInput.from_exchange_graph(
            heisenberg_model.magnetic_structures[0],
            heisenberg_model.sublattice_ids[0],
            heisenberg_model.igraph,
            settings,
        )
        vampire_input.write_input(".")
        run_vampire()
        return VampireTaskDocument(settings=settings, output=VampireOutput.from_file())

    def scan_settings(self, heisenberg_model: HeisenbergModel) -> MonteCarloSettings:
        """Return the settings of the scan of `heisenberg_model`."""
        if self.max_temperature_per_mean_field_tc is None:
            return self.settings
        max_temperature = (
            self.max_temperature_per_mean_field_tc
            * heisenberg_model.mean_field_critical_temperature
        )
        temperature_step = max_temperature / self.total_steps
        return MonteCarloSettings(
            system_size=self.settings.system_size,
            equilibration_steps=self.settings.equilibration_steps,
            averaging_steps=self.settings.averaging_steps,
            min_temperature=temperature_step,
            max_temperature=max_temperature,
            temperature_step=temperature_step,
        )
