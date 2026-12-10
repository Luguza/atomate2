"""Schemas for magnetic exchange (Heisenberg + VAMPIRE) calculations."""

from __future__ import annotations

import warnings
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
from pymatgen.core.structure import Structure
from pymatgen.io.vampire import MonteCarloSettings, VampireOutput

# What one round's check decides: stop converged, compute more orderings for the same
# shell step, or move to the next shell step.
StepDecision = Literal["converged", "more_orderings", "next_shell"]

# Why the loop ended: converged; the fit still poor at the last shell step (not
# Heisenberg-like); the shell steps, the candidates or the statics budget ran out.
StopReason = Literal[
    "converged",
    "model_limited",
    "shells_exhausted",
    "candidates_exhausted",
    "budget_reached",
]

# Pydantic config that writes an infinite float as `Infinity` in JSON, not `null`,
# so it reloads as a float.
JSON_INFINITY_CONFIG = ConfigDict(ser_json_inf_nan="constants")


class CandidatePool(BaseModel):
    """The enumerated orderings, the parent mesh they all fit, and the shell steps."""

    candidates: list[Structure] = Field(
        description="Orderings whose supercell folds the parent mesh onto itself."
    )
    parent_kpoint_mesh: tuple[int, int, int] = Field(
        description="Gamma-centred mesh of the parent cell that every static samples."
    )
    shell_steps: list[int] = Field(
        description="Shell counts, ascending, that add a J the candidates resolve; a "
        "shell count that adds no J is skipped."
    )


class ShellRound(BaseModel):
    """Summary of one round: its fit at shell step k against k-1, and the decision."""

    model_config = JSON_INFINITY_CONFIG

    shells: int = Field(description="Shell count of this round's step.")
    added_atom_counts: list[int] = Field(
        description="The atoms in each ordering this round added, one per ordering."
    )
    stable_orderings: int = Field(
        description="Orderings fitted: those whose moments stayed near the lowest "
        "ordering's, from this and earlier rounds."
    )
    dropped_exchange: list[str] = Field(
        description="J's the stable orderings cannot separate, so the fit left out."
    )
    cross_validated_r_squared: float = Field(
        description="Share of the energy variance the fit predicts for orderings it "
        "left out."
    )
    exchange_shift: float = Field(
        description="Largest change of a J from the previous step's fit, in combined "
        "standard errors; a new J counts as 0 at the previous step."
    )
    decision: StepDecision = Field(description="What the round's check decided.")


class ExchangeFit(BaseModel):
    """The final Heisenberg model of the shell loop and how the loop ended."""

    model_config = JSON_INFINITY_CONFIG

    heisenberg_model: HeisenbergModel = Field(
        description="The model at the final shell count, fitted on stable orderings."
    )
    shells: int = Field(description="Shell count of heisenberg_model.")
    exchange_standard_errors: dict[str, float] = Field(
        description="Standard error of each J in meV/muB^2, from the fit's covariance."
    )
    rounds: list[ShellRound] = Field(description="One summary per round.")
    stop_reason: StopReason = Field(description="Why the loop ended.")


class ExchangeDocument(BaseModel):
    """Final document with fitted Heisenberg exchange parameters and Tc.

    This is the output of the exchange workflow. The VAMPIRE fields are set only if
    the Monte Carlo critical-temperature step was run.
    """

    model_config = JSON_INFINITY_CONFIG

    formula: str = Field(
        description="Formula taken from pymatgen.core.structure.Structure.formula."
    )
    formula_pretty: str = Field(description="Cleaned representation of the formula.")
    parent_structure: Structure = Field(
        description="The paramagnetic parent cell the orderings were mapped onto."
    )
    shells: int = Field(description="Shell count of the final model.")
    residual_standard_error: float = Field(
        description="Residual standard error of the final fit, in meV per magnetic "
        "ion: sqrt(RSS / (n - p)) with RSS the sum of squared fit errors, n the "
        "orderings and p the fitted parameters, E0 included; infinite for n = p.",
    )
    leave_one_out_error: float = Field(
        description="RMS error of predicting each ordering's energy from a fit to all "
        "the others, in meV per magnetic ion; infinite if one ordering alone fixes "
        "a J.",
    )
    ex_params: dict[str, float] = Field(
        description="Fitted exchange parameters keyed by interaction label. The "
        "J_ij are in meV/muB^2 (they multiply the raw moments); the included 'E0' "
        "offset is in eV per magnetic ion.",
    )
    exchange_standard_errors: dict[str, float] = Field(
        description="Standard error of each J in meV/muB^2."
    )
    heisenberg_model: HeisenbergModel = Field(
        description="The fitted Heisenberg model, with the exchange matrix it was "
        "fitted from."
    )
    rounds: list[ShellRound] = Field(description="One summary per round of statics.")
    stop_reason: StopReason = Field(description="Why the loop ended.")
    loop_limits: dict[str, float] = Field(
        description="The settings that bounded and judged the loop."
    )
    parent_kpoint_mesh: tuple[int, int, int] = Field(
        description="Gamma-centred mesh of the parent cell that every static sampled, "
        "each in its own supercell."
    )
    vampire_settings: MonteCarloSettings | None = Field(
        None, description="Settings of the VAMPIRE Monte Carlo scan, if run."
    )
    vampire_output: VampireOutput | None = Field(
        None, description="Temperature scan of the VAMPIRE Monte Carlo run, if run."
    )
    critical_temperature: float | None = Field(
        None,
        description="Critical (Curie/Neel) temperature in Kelvin from VAMPIRE, if run "
        "and its scan brackets the transition.",
    )

    @classmethod
    def from_fit(
        cls,
        fit: ExchangeFit,
        pool: CandidatePool,
        parent_structure: Structure,
        loop_limits: dict[str, float],
        vampire_output: VampireOutput | None = None,
        vampire_settings: MonteCarloSettings | None = None,
    ) -> ExchangeDocument:
        """Construct an ExchangeDocument from the loop's fit and optional VAMPIRE run.

        If the VAMPIRE scan does not bracket the order-disorder transition, this
        warns and leaves critical_temperature None; the scan itself is kept.
        """
        model = fit.heisenberg_model
        return cls(
            formula=parent_structure.formula,
            formula_pretty=parent_structure.reduced_formula,
            parent_structure=parent_structure,
            shells=fit.shells,
            residual_standard_error=model.residual_standard_error,
            leave_one_out_error=model.leave_one_out_error,
            ex_params=model.ex_params,
            exchange_standard_errors=fit.exchange_standard_errors,
            heisenberg_model=model,
            rounds=fit.rounds,
            stop_reason=fit.stop_reason,
            loop_limits=loop_limits,
            parent_kpoint_mesh=pool.parent_kpoint_mesh,
            vampire_settings=vampire_settings,
            vampire_output=vampire_output,
            critical_temperature=(
                critical_temperature_or_none(vampire_output) if vampire_output else None
            ),
        )


def critical_temperature_or_none(vampire_output: VampireOutput) -> float | None:
    """Return the scan's critical temperature, or None and a warning if it is missed."""
    try:
        return vampire_output.critical_temperature
    except ValueError as error:
        warnings.warn(f"No critical temperature: {error}", stacklevel=2)
        return None
