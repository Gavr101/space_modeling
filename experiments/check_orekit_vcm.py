"""Deterministic SHORT validation only: both exports, all forces and demo notebook."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path
import pandas as pd
from orekit_vcm.analysis import save_scenario_comparison
from orekit_vcm.config import ForceScenario
from orekit_vcm.bstar import load_bstar
from orekit_vcm.data import file_sha256, load_sample
from experiments.run_orekit_full_baseline import DEFAULT_DATA_ROOT, run_experiment
from experiments.run_dsgp4_vcm import run_experiment as run_dsgp4
from orekit_vcm.comparison import compare_runs
DEFAULT_RESULTS_ROOT = Path('results/orekit_vcm/orekit_ekf_v2_split')

def execute_demo(output: Path, data_root: Path = DEFAULT_DATA_ROOT, bstar_root: Path | None = None) -> Path:
    """Execute the saved notebook using THIS interpreter, not an external kernel."""
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    project = Path(__file__).resolve().parents[1]
    kernel_root = output / 'kernels'
    spec = kernel_root / 'space-modeling-local'
    spec.mkdir(parents=True, exist_ok=True)
    (spec / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'Python (.venv)', 'language': 'python'}), encoding='utf-8')
    manager = KernelManager(kernel_name='space-modeling-local', connection_file=str((output / 'kernel_connection.json').resolve()),
                            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root.resolve())]))
    notebook = nbformat.read(project / 'notebooks/orekit_vcm_10_demo.ipynb', as_version=4)
    notebook.cells.insert(0, nbformat.v4.new_code_cell('from pathlib import Path\n'
        f'data_root = Path({str(data_root.resolve())!r})\n'
        f'bstar_root = Path({str((bstar_root or data_root / "bstar_history").resolve())!r})\n'
        f'demo_root = Path({str((output / "demo").resolve())!r})'))
    client = NotebookClient(notebook, km=manager, timeout=600, resources={'metadata': {'path': str(project)}})
    try:
        client.execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        manager.cleanup_resources()
    path = output / 'orekit_vcm_10_demo.executed.ipynb'
    nbformat.write(notebook, path)
    return path

def run_short_check(data_root: Path, output: Path, bstar_root: Path | None = None) -> dict:
    """Use a fixed, recorded selection; final report cannot be mistaken for full validation."""
    output.mkdir(parents=True, exist_ok=True)
    report = {'kind': 'short_check_not_full_validation', 'samples': {}, 'python_executable': sys.executable}
    for sample in ('10', '100'):
        pairs, metadata, manifest = load_sample(data_root, sample)
        _, bstar_manifest = load_bstar(bstar_root or data_root / 'bstar_history', sample, metadata.reset_index(), manifest)
        common = dict(data_root=data_root, results_root=output/'orekit')
        first_segment = pairs[0].segment_id
        boundary = next(p for p in pairs if p.segment_id != first_segment)
        last = next(p for p in reversed(pairs) if p.segment_id == first_segment)
        elliptic = [p for p in pairs if float(metadata.loc[p.initial_observation_id, 'eccentricity']) >= .5]
        if not elliptic:
            raise ValueError('Short check requires a high-eccentricity segment')
        high_e = min(elliptic, key=lambda p: (p.horizon_seconds, -float(metadata.loc[p.initial_observation_id, 'eccentricity']), p.pair_id))
        full = run_experiment(sample, ForceScenario(), max_pairs=3, checkpoint_every=1, **common)
        sgp4 = run_dsgp4(sample, max_pairs=3, checkpoint_every=1, data_root=data_root,
            bstar_root=bstar_root, results_root=output/'dsgp4')
        comparison = compare_runs(full, sgp4, output/f'comparisons/validation_{sample}')
        edge = run_experiment(sample, ForceScenario(), pair_ids=[last.pair_id, boundary.pair_id], checkpoint_every=1,
                              **common, include_sgp4=False)
        if not pd.read_parquet(edge / 'pairs.parquet').ekf_reset.all():
            raise RuntimeError('Boundary must reset EKF')
        high = run_experiment(sample, ForceScenario(), pair_ids=[high_e.pair_id], checkpoint_every=1,
                              **common, include_sgp4=False)
        levels = (70, 60, 50, 20, 10, 5, 2)
        gravity = {f'gravity_{level}x{level}': run_experiment(sample,
            ForceScenario(name=f'gravity_{level}x{level}', gravity_degree=level, gravity_order=level),
            max_pairs=1, **common, include_sgp4=False) for level in levels}
        save_scenario_comparison(gravity, output / f'validation_{sample}/gravity_sweep')
        control = ForceScenario(name='ablation_full_70x70')
        ablation = {control.name: run_experiment(sample, control, max_pairs=1,
            **common, include_sgp4=False)}
        for field in ('drag', 'sun', 'moon', 'srp', 'earth_radiation', 'solid_tides', 'ocean_tides', 'relativity'):
            scenario = replace(control, name=f'without_{field}', **{field: False})
            ablation[scenario.name] = run_experiment(sample, scenario, max_pairs=1,
                **common, include_sgp4=False)
        save_scenario_comparison(ablation, output / f'validation_{sample}/force_ablation')
        report['samples'][sample] = {'input_counts': manifest['preflight'], 'bstar_coverage': bstar_manifest['coverage'][sample], 'baseline': str(full),
            'dsgp4_baseline': str(sgp4), 'comparison': str(comparison), 'baseline_run': json.loads((full / 'run.json').read_text('utf-8'))['successful_pairs'],
            'boundary_pairs': [last.pair_id, boundary.pair_id], 'boundary_output': str(edge),
            'high_e_pair': high_e.pair_id, 'high_e_eccentricity': float(metadata.loc[high_e.initial_observation_id, 'eccentricity']),
            'high_e_horizon_seconds': high_e.horizon_seconds, 'high_e_output': str(high),
            'gravity_levels': list(levels), 'ablation_scenarios': list(ablation)}
        (output / 'short_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    notebook = execute_demo(output, data_root, bstar_root)
    report.update(executed_notebook=str(notebook), notebook_sha256=file_sha256(notebook), passed=True)
    (output / 'short_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--bstar-root', type=Path)
    parser.add_argument('--results-root', type=Path, default=DEFAULT_RESULTS_ROOT / 'short_check')
    args = parser.parse_args()
    print(json.dumps(run_short_check(args.data_root, args.results_root, args.bstar_root), indent=2))

if __name__ == '__main__':
    main()
