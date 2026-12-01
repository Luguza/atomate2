"""Schemas for magnetic exchange (Heisenberg + VAMPIRE) calculations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pymatgen.analysis.magnetism.heisenberg import HeisenbergModel
from pymatgen.core.structure import Structure
from pymatgen.io.vampire import MonteCarloSettings, VampireOutput

# Why the convergence loop ended: the fit met the tolerance, every candidate was
# computed, or a round did not lower the leave-one-out error.
StopReason = Literal["converged", "candidates_exhausted", "stalled"]

# Pydantic config that writes an infinite float as `Infinity` in JSON, not `null`,
# so it reloads as a float.
JSON_INFINITY_CONFIG = ConfigDict(ser_json_inf_nan="constants")


class ExchangeRound(BaseModel):
    """Summary of the Heisenberg fit after one round of selected orderings."""

    model_config = JSON_INFINITY_CONFIG

    added_atom_counts: list[int] = Field(
        description="The atoms in each ordering this round added, one entry per "
        "ordering."
    )
    total_orderings: int = Field(
        description="Number of orderings the fit used, from this and earlier rounds."
    )
    ex_params: dict[str, float] = Field(
        description="Fitted J_ij in meV/muB^2 and 'E0' in eV per magnetic ion."
    )
    residual_standard_error: float = Field(
        description="Residual standard error of the fit in meV per magnetic ion, "
        "sqrt(RSS / (n - p)) with RSS the sum of squared fit errors, n the orderings "
        "and p the fitted parameters, E0 included; infinite for n = p."
    )
    leave_one_out_error: float = Field(
        description="RMS error of predicting each ordering's energy from a fit to all "
        "the others, in meV per magnetic ion; infinite if one ordering alone fixes a J."
    )

    @classmethod
    def from_model(
        cls, heisenberg_model: HeisenbergModel, added_atom_counts: list[int]
    ) -> ExchangeRound:
        """Construct the summary of a round from the model fitted after it.

        Parameters
        ----------
        heisenberg_model : HeisenbergModel
            The model fitted on the orderings of this and earlier rounds.
        added_atom_counts : list[int]
            The atoms in each ordering this round added.
        """
        return cls(
            added_atom_counts=added_atom_counts,
            total_orderings=len(heisenberg_model.structures),
            ex_params=heisenberg_model.ex_params,
            residual_standard_error=heisenberg_model.residual_standard_error,
            leave_one_out_error=heisenberg_model.leave_one_out_error,
        )


class ExchangeFit(BaseModel):
    """Final Heisenberg model of the convergence loop and the summary of each round."""

    model_config = JSON_INFINITY_CONFIG

    heisenberg_model: HeisenbergModel = Field(
        description="The model fitted on the orderings of all rounds."
    )
    rounds: list[ExchangeRound] = Field(
        description="One summary per round, in the order the rounds ran."
    )
    stop_reason: StopReason = Field(description="Why the loop ended.")


class ExchangeDocument(BaseModel):
    """Final document with fitted Heisenberg exchange parameters and Tc.

    This is the output of the ExchangeMaker workflow. The Heisenberg fields are
    always populated; the VAMPIRE fields are populated only if the Monte Carlo
    critical-temperature step was run.
    """

    model_config = JSON_INFINITY_CONFIG

    formula: str | None = Field(
        None,
        description="Formula taken from pymatgen.core.structure.Structure.formula.",
    )
    formula_pretty: str | None = Field(
        None,
        description="Cleaned representation of the formula.",
    )
    parent_structure: Structure | None = Field(
        None,
        description="The paramagnetic parent cell the orderings were mapped onto.",
    )
    heisenberg_settings: dict | None = Field(
        None,
        description="The {cutoff, symprec} the HeisenbergMapper fitted the model with.",
    )
    vampire_settings: MonteCarloSettings | None = Field(
        None, description="Settings of the VAMPIRE Monte Carlo scan, if run."
    )
    residual_standard_error: float | None = Field(
        None,
        description="Residual standard error of the fit that produced ex_params, in "
        "meV per magnetic ion: sqrt(RSS / (n - p)) with RSS the sum of squared fit "
        "errors, n the orderings and p the fitted parameters, E0 included. It "
        "estimates the noise in the energies; infinite for n = p, where the fit is "
        "exact.",
    )
    leave_one_out_error: float | None = Field(
        None,
        description="RMS error of predicting each ordering's energy from a fit to all "
        "the others, in meV per magnetic ion; the measure the convergence loop stops "
        "on, and infinite if one ordering alone fixes a J.",
    )
    ex_params: dict | None = Field(
        None,
        description="Fitted exchange parameters keyed by interaction label. The "
        "J_ij are in meV/muB^2 (they multiply the raw moments); the included 'E0' "
        "offset is in eV per magnetic ion.",
    )
    ex_mat: dict | None = Field(
        None,
        description="Heisenberg Hamiltonian matrix used for the Heisenberg model fit.",
    )
    heisenberg_model: dict | None = Field(
        None, description="Full HeisenbergModel as a serialized dict (as_dict())."
    )
    rounds: list[ExchangeRound] | None = Field(
        None,
        description="Fit summary after each round of the convergence loop.",
    )
    stop_reason: StopReason | None = Field(
        None,
        description="Why the convergence loop ended; only 'converged' means the fit "
        "met leave_one_out_tolerance.",
    )
    loop_limits: dict[str, float] | None = Field(
        None,
        description="The limits of the convergence loop the fit ran with: the maker's "
        "leave_one_out_tolerance and max_magnetic_sites, and the fixed "
        "max_cell_size and orderings_per_parameter.",
    )
    vampire_output: VampireOutput | None = Field(
        None, description="Temperature scan of the VAMPIRE Monte Carlo run, if run."
    )
    critical_temperature: float | None = Field(
        None,
        description="Critical (Curie/Neel) temperature in Kelvin from VAMPIRE, if run.",
    )

    @classmethod
    def from_model(
        cls,
        heisenberg_model: HeisenbergModel,
        parent_structure: Structure,
        rounds: list[ExchangeRound] | None = None,
        stop_reason: StopReason | None = None,
        loop_limits: dict[str, float] | None = None,
        vampire_output: VampireOutput | None = None,
        vampire_settings: MonteCarloSettings | None = None,
    ) -> ExchangeDocument:
        """Construct an ExchangeDocument from a fitted model and optional VAMPIRE run.

        Parameters
        ----------
        heisenberg_model : HeisenbergModel
            The fitted Heisenberg model from pymatgen's HeisenbergMapper.
        parent_structure : Structure
            The paramagnetic parent cell the model was fitted on.
        rounds : list[ExchangeRound] or None
            The fit summary of each round of the convergence loop.
        stop_reason : StopReason or None
            Why the convergence loop ended.
        loop_limits : dict[str, float] or None
            The limits of the convergence loop the fit ran with.
        vampire_output : VampireOutput or None
            The VAMPIRE temperature scan, if the critical-temperature step was run.
        vampire_settings : MonteCarloSettings or None
            The settings of that scan, if run.

        Raises
        ------
        ValueError
            If the VAMPIRE scan does not bracket the order-disorder transition.
        """
        return cls(
            formula=parent_structure.formula,
            formula_pretty=parent_structure.composition.reduced_formula,
            parent_structure=parent_structure,
            heisenberg_settings={
                "cutoff": heisenberg_model.cutoff,
                "symprec": heisenberg_model.symprec,
            },
            vampire_settings=vampire_settings if vampire_output else None,
            residual_standard_error=heisenberg_model.residual_standard_error,
            leave_one_out_error=heisenberg_model.leave_one_out_error,
            ex_params=heisenberg_model.ex_params,
            ex_mat=heisenberg_model.ex_mat.to_dict(),
            heisenberg_model=heisenberg_model.as_dict(),
            rounds=rounds,
            stop_reason=stop_reason,
            loop_limits=loop_limits,
            vampire_output=vampire_output,
            critical_temperature=(
                vampire_output.critical_temperature if vampire_output else None
            ),
        )
