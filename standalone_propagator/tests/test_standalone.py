"""Проверки самодостаточности независимого проекта."""

from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys
import textwrap

import nbformat
import numpy as np

from propagator import ForceSettings, Spacecraft
from propagator.reference import load_reference_orbit


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INITIAL_STATE = np.array([7_000_000.0, 0.0, 0.0, 0.0, 7_500.0, 1_000.0])
EPOCH_SECONDS = 1_704_067_200.0


def test_public_api_has_no_optimization() -> None:
    package = importlib.import_module("propagator")
    assert not hasattr(package, "optimize")
    assert not (PROJECT_ROOT / "propagator" / "optimization.py").exists()


def test_spacecraft_short_propagation() -> None:
    spacecraft = Spacecraft(
        forces=ForceSettings(
            gravity_degree=8,
            gravity_order=8,
            density_model=None,
            third_body_sun=False,
            third_body_moon=False,
        )
    )
    times, states = spacecraft.propagate(
        INITIAL_STATE,
        epoch_seconds=EPOCH_SECONDS,
        duration_seconds=120.0,
        step_seconds=60.0,
    )
    assert times.shape == (3,)
    assert states.shape == (3, 6)
    assert np.all(np.isfinite(states))


def test_reference_loader_uses_bundled_eof() -> None:
    path = next((PROJECT_ROOT / "data" / "eof").glob("S1B*.EOF"))
    reference = load_reference_orbit(path, duration_hours=0.1, step_seconds=60.0)
    assert reference.states.shape == (7, 6)
    assert np.all(np.isfinite(reference.states))


def test_orekit_short_propagation() -> None:
    # JVM запускается в отдельном процессе: JPype на Windows может печатать
    # диагностический access violation уже после успешного завершения тестов.
    script = textwrap.dedent(
        """
        import numpy as np
        from propagator import ForceSettings, OrekitSpacecraft

        spacecraft = OrekitSpacecraft(
            forces=ForceSettings(
                gravity_degree=8,
                gravity_order=8,
                density_model=None,
                third_body_sun=False,
                third_body_moon=False,
            ),
            position_tolerance_m=10.0,
        )
        times, states = spacecraft.propagate(
            np.array([7_000_000.0, 0.0, 0.0, 0.0, 7_500.0, 1_000.0]),
            epoch_seconds=1_704_067_200.0,
            duration_seconds=60.0,
            step_seconds=60.0,
        )
        assert times.shape == (2,)
        assert states.shape == (2, 6)
        assert not spacecraft.capability_warnings
        print('OREKIT_SMOKE_OK')
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OREKIT_SMOKE_OK" in result.stdout


def test_notebooks_are_valid_and_have_no_optimization_imports() -> None:
    notebook_paths = sorted((PROJECT_ROOT / "notebooks").glob("7_*.ipynb"))
    assert len(notebook_paths) == 2
    for path in notebook_paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        source = "\n".join(cell.source for cell in notebook.cells)
        assert "optimization" not in source
        assert "optimize(" not in source
        assert "dynamics" not in source
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
