import json
import subprocess
import sys

import pytest

from physchem_engine.cli import main


def test_cli_mass_and_balance(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["mass", "H2O"]) == 0
    mass_data = json.loads(capsys.readouterr().out)
    assert mass_data["formula"] == "H2O"
    assert abs(mass_data["molar_mass"] - 18.015) < 1e-3

    assert main(["balance", "Fe + O2 -> Fe2O3"]) == 0
    balance_data = json.loads(capsys.readouterr().out)
    assert balance_data["coefficients"] == ["4", "3", "2"]


def test_cli_kinetics_thermo_and_orbit(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["arrhenius", "--a", "1e13", "--ea", "75000", "--t", "298.15"]) == 0
    arr_data = json.loads(capsys.readouterr().out)
    assert arr_data["rate_constant"] > 0.0

    assert main(["decay", "--c0", "2.0", "--k", "0.05", "--t", "0.0"]) == 0
    decay_data = json.loads(capsys.readouterr().out)
    assert abs(decay_data["concentration"] - 2.0) < 1e-12

    assert main(["decay", "--c0", "2.0", "--k", "0.5", "--t", "0.0", "--half-life"]) == 0
    hl_data = json.loads(capsys.readouterr().out)
    assert abs(hl_data["half_life"] - 1.3862943611198906) < 1e-12

    assert main(["gibbs", "--h", "50000", "--s", "100", "--t", "300"]) == 0
    gibbs_data = json.loads(capsys.readouterr().out)
    assert abs(gibbs_data["gibbs_free_energy"] - 20000.0) < 1e-9

    assert main(["equilibrium", "--dg", "0.0", "--t", "298.15"]) == 0
    eq_data = json.loads(capsys.readouterr().out)
    assert abs(eq_data["equilibrium_constant"] - 1.0) < 1e-12

    assert main(["orbit", "--radius", "1.495978707e11"]) == 0
    orbit_data = json.loads(capsys.readouterr().out)
    assert abs(orbit_data["period_days"] - 365.256) < 0.05

    assert (
        main(
            [
                "eos",
                "--tc",
                "507.6",
                "--pc",
                "3025000",
                "--omega",
                "0.2975",
                "--t",
                "400",
                "--p",
                "1000000",
            ]
        )
        == 0
    )
    eos_data = json.loads(capsys.readouterr().out)
    assert eos_data["phase"] == "l/g"
    assert abs(eos_data["liquid"]["molar_volume"] - 0.000156073) < 1e-6

    assert main(["eyring", "--dh", "75000", "--ds", "-30", "--t", "298.15"]) == 0
    eyring_data = json.loads(capsys.readouterr().out)
    assert eyring_data["rate_constant"] > 0.0

    assert (
        main(
            [
                "propagate",
                "--r0",
                "7000000",
                "-12124000",
                "0",
                "--v0",
                "2667.9",
                "4621.0",
                "0",
                "--tof",
                "3600",
                "--mu",
                "3.986004418e14",
            ]
        )
        == 0
    )
    prop_data = json.loads(capsys.readouterr().out)
    assert abs(prop_data["position"][0] / 1000.0 - (-3297.77)) < 2.0

    assert main(["nasa7", "H2O", "--t", "298.15"]) == 0
    nasa_data = json.loads(capsys.readouterr().out)
    assert abs(nasa_data["enthalpy_j_mol"] - (-241_826.0)) < 500.0

    assert (
        main(
            [
                "gibbs-eq",
                "--species",
                "CO",
                "H2O",
                "CO2",
                "H2",
                "--init",
                "CO=1",
                "H2O=1",
                "--t",
                "1000",
            ]
        )
        == 0
    )
    eq_mix_data = json.loads(capsys.readouterr().out)
    assert eq_mix_data["element_residual"] < 1e-11
    assert abs(eq_mix_data["total_moles"] - 2.0) < 1e-10


def test_cli_invalid_input_returns_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["mass", "NotAnElement99"]) == 2
    err_data = json.loads(capsys.readouterr().err)
    assert "error" in err_data


def test_cli_subprocess_version_e2e() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "physchem_engine.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "physchem-engine" in proc.stdout
