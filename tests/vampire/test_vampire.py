"""Tests for running VAMPIRE on a fitted Heisenberg model."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from jobflow import run_locally
from pymatgen.analysis.magnetism.heisenberg import HeisenbergMapper, HeisenbergModel
from pymatgen.core import Lattice, Structure
from pymatgen.io.vampire import MonteCarloSettings, VampireOutput
from pytest import approx

from atomate2.vampire.jobs import VampireMaker
from atomate2.vampire.schemas import VampireTaskDocument
from atomate2.vampire.run import STDERR_FILE, STDOUT_FILE, run_vampire

EXCHANGE = -10.0  # meV per bond of the square lattice below
PYTHON = Path(sys.executable).as_posix()  # forward slashes survive shlex.split


def square_lattice_ordering(spins: list[list[int]]) -> Structure:
    """Return a square lattice of Fe, 1 Angstrom apart, with moments `spins`."""
    num_rows, num_columns = len(spins), len(spins[0])
    lattice = Lattice.from_parameters(num_columns, num_rows, 10, 90, 90, 90)
    coords = [
        [column / num_columns, row / num_rows, 0.5]
        for row in range(num_rows)
        for column in range(num_columns)
    ]
    magmoms = [float(spin) for spin_row in spins for spin in spin_row]
    return Structure(
        lattice, ["Fe"] * len(coords), coords, site_properties={"magmom": magmoms}
    )


def square_lattice_energy(spins: list[list[int]]) -> float:
    """Return the energy (eV) of `spins` under one nearest-neighbor EXCHANGE."""
    num_rows, num_columns = len(spins), len(spins[0])
    bond_spin_products = sum(
        spins[row][column]
        * (spins[row][(column + 1) % num_columns] + spins[(row + 1) % num_rows][column])
        for row in range(num_rows)
        for column in range(num_columns)
    )
    return -EXCHANGE / 1000 * bond_spin_products


@pytest.fixture
def heisenberg_model() -> HeisenbergModel:
    orderings = [[[1, 1], [1, 1]], [[1, -1], [-1, 1]]]  # ferromagnet, checkerboard
    mapper = HeisenbergMapper(
        [square_lattice_ordering(spins) for spins in orderings],
        [square_lattice_energy(spins) for spins in orderings],
    )
    return mapper.get_heisenberg_model()


def test_vampire_maker_returns_the_scan_and_its_settings(
    heisenberg_model, mock_vampire, tmp_path
):
    maker = VampireMaker()
    job = maker.make(heisenberg_model)

    response = run_locally(
        job, root_dir=tmp_path, create_folders=True, ensure_success=True
    )
    document = response[job.uuid][1].output

    assert isinstance(document, VampireTaskDocument)
    assert isinstance(document.output, VampireOutput)
    assert document.output.critical_temperature == mock_vampire
    assert document.settings == maker.scan_settings(heisenberg_model)


def test_scan_ends_at_a_multiple_of_the_mean_field_temperature(heisenberg_model):
    maker = VampireMaker(max_temperature_per_mean_field_tc=1.25, total_steps=100)

    settings = maker.scan_settings(heisenberg_model)

    max_temperature = 1.25 * heisenberg_model.mean_field_critical_temperature
    assert settings.max_temperature == approx(max_temperature)
    assert settings.min_temperature == approx(max_temperature / 100)
    assert settings.temperature_step == approx(max_temperature / 100)


def test_scan_keeps_the_monte_carlo_steps_of_the_settings(heisenberg_model):
    steps = MonteCarloSettings(equilibration_steps=5000, averaging_steps=10000)

    settings = VampireMaker(settings=steps).scan_settings(heisenberg_model)

    assert settings.equilibration_steps == 5000
    assert settings.averaging_steps == 10000


def test_without_a_mean_field_multiple_the_scan_keeps_its_range(heisenberg_model):
    fixed = MonteCarloSettings(max_temperature=1500)
    maker = VampireMaker(settings=fixed, max_temperature_per_mean_field_tc=None)

    assert maker.scan_settings(heisenberg_model) == fixed


def test_run_vampire_logs_stdout_and_stderr(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    command = (
        f"{PYTHON} -c \"import sys; print('to stdout'); print('to stderr', "
        'file=sys.stderr)"'
    )

    run_vampire(command)

    assert (tmp_path / STDOUT_FILE).read_text().strip() == "to stdout"
    assert (tmp_path / STDERR_FILE).read_text().strip() == "to stderr"


def test_run_vampire_raises_on_a_failed_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(subprocess.CalledProcessError):
        run_vampire(f'{PYTHON} -c "raise SystemExit(1)"')
