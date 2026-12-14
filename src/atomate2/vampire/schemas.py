"""Document of a VAMPIRE Monte Carlo temperature scan."""

from __future__ import annotations

from pydantic import BaseModel, Field
from pymatgen.io.vampire import MonteCarloSettings, VampireOutput


class VampireTaskDocument(BaseModel):
    """The settings a VAMPIRE temperature scan ran with and the scan they gave."""

    settings: MonteCarloSettings = Field(
        description="Box size, Monte Carlo steps and temperature range of the scan."
    )
    output: VampireOutput = Field(description="The temperature scan VAMPIRE wrote.")
