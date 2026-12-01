"""Маршрутизация выборок/этапов без запуска численных экспериментов."""
from concurrent.futures import Future
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

from orbit_propagators import DataPaths, ablation_scenarios
from orbit_propagators.config import load_config
from orbit_propagators.gravity_ablation import gravity_scenarios
from orbit_propagators.planning import experiment_jobs, pilot_directory, report_directory


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / 'experiment.json')[0]


def tiny_sample():
    obs = pd.DataFrame({'norad_id': [1, 2]}, index=['a', 'b'])
    starts = pd.DataFrame({'norad_id': [1, 2], 'start_id': ['a', 'b']})
    pairs = pd.DataFrame({'start_id': ['a', 'b'], 'pair_id': ['pa', 'pb'], 'horizon_s': [60., 120.]})
    return obs, starts, pairs, {'sample_hash': 'verified'}


@pytest.mark.parametrize('sample', ['10', '100'])
def test_all_contains_both_studies_without_duplicate_full(sample, cfg):
    jobs = experiment_jobs(sample, 'all', cfg['ablation']['scenarios'])
    assert len(jobs) == 16
    assert {s for s, _, _ in jobs} == {sample}
    assert jobs.count((sample, 'orekit', 'full')) == 1
    assert (sample, 'dsgp4', 'fit_lm') in jobs
    assert {name for _, model, name in jobs if model == 'orekit'} == set(ablation_scenarios()) | set(gravity_scenarios())


@pytest.mark.parametrize('sample', ['10', '100'])
@pytest.mark.parametrize('command', ['comparison', 'ablation', 'all'])
def test_cli_dispatches_only_selected_sample_and_studies(sample, command, cfg, tmp_path, monkeypatch):
    import orbit_propagators.__main__ as cli
    import orbit_propagators.runner as runner
    import orbit_propagators.convergence as convergence
    import orbit_propagators.bstar as bstar
    import orbit_propagators.analysis as analysis
    import orbit_propagators.notebooks as notebooks
    events = {'runs': [], 'pilots': [], 'gravity_pilots': [], 'reports': [], 'notebooks': [], 'prepare': []}
    monkeypatch.setattr(cli, 'load_config', lambda path: (cfg, DataPaths(), tmp_path))
    def prepare(config, paths, root, chosen):
        events['prepare'].append(chosen)
        return {chosen: tiny_sample()}, {'model_data': {'hash': 'value'}, chosen: {'hash': 'vcm'}}
    monkeypatch.setattr(cli, 'prepare', prepare)
    def pilot(config, paths, output, inputs, *, sample):
        events['pilots'].append((sample, output, inputs))
        return {'status': 'passed', 'accepted_max_step_seconds': 30.}
    monkeypatch.setattr(convergence, 'run_convergence', pilot)
    def gravity_pilot(config, paths, output, **kwargs):
        events['gravity_pilots'].append((output, kwargs))
        return {'status': 'passed', 'accepted_max_step_seconds': 15.}
    monkeypatch.setattr(cli, 'run_gravity_convergence', gravity_pilot)
    monkeypatch.setattr(bstar, 'load_bstar', lambda *args: (pd.DataFrame(), {'hash': 'bstar'}))
    monkeypatch.setattr(runner, 'run_model', lambda **kwargs: events['runs'].append(kwargs))
    monkeypatch.setattr(analysis, 'build_reports', lambda *args, **kwargs: events['reports'].append(kwargs))
    monkeypatch.setattr(notebooks, 'write_notebooks', lambda *args, **kwargs: events['notebooks'].append(kwargs))
    monkeypatch.setattr(cli, 'print_results', lambda *args: None)
    monkeypatch.setattr(sys, 'argv', ['orbit_propagators', command, '--sample', sample])
    cli.main()
    assert events['prepare'] == [sample]
    assert len(events['pilots']) == 1 and events['pilots'][0][0] == sample
    assert events['pilots'][0][1] == pilot_directory(tmp_path, sample)
    assert {item['sample'] for item in events['runs']} == {sample}
    full = [item for item in events['runs'] if item['model'] == 'orekit' and item['scenario'] == 'full']
    assert len(full) == 1
    assert full[0]['integrator']['max_step_seconds'] == 30.
    assert full[0]['input_provenance']['convergence']['accepted_max_step_seconds'] == 30.
    gravity_runs = [item for item in events['runs'] if item['scenario'] in gravity_scenarios()]
    if command == 'comparison':
        assert not events['gravity_pilots'] and not gravity_runs
    else:
        [(gravity_output, gravity_args)] = events['gravity_pilots']
        assert gravity_output == pilot_directory(tmp_path, sample) / 'gravity'
        assert gravity_args['initial_step'] == 30.
        assert len(gravity_runs) == 5
        for item in gravity_runs:
            assert item['forces'] == gravity_scenarios()[item['scenario']]
            assert item['integrator']['max_step_seconds'] == 15.
            assert item['input_provenance']['convergence']['accepted_max_step_seconds'] == 15.
    if command == 'ablation':
        assert len(events['runs']) == 15
        assert all(item['model'] == 'orekit' for item in events['runs'])
    elif command == 'comparison':
        assert len(events['runs']) == 3  # first-start dSGP4 pilot + the two models
        assert all(item['scenario'] in ('full', 'fit_lm') for item in events['runs'])
    else:
        assert len(events['runs']) == 17  # dSGP4 pilot + 16 distinct main model/scenario jobs
    studies = (command,) if command in ('comparison', 'ablation') else ('comparison', 'ablation')
    assert events['reports'] == [{'sample': sample, 'studies': studies}]
    assert events['notebooks'] == [{'sample': sample, 'studies': studies}]


def test_prepare_never_reads_other_sample(cfg, tmp_path, monkeypatch):
    import orbit_propagators.__main__ as cli
    calls = []
    def load(root, sample):
        calls.append(sample)
        return tiny_sample()
    monkeypatch.setattr(cli, 'load_sample', load)
    monkeypatch.setattr(cli, 'model_data_hashes', lambda paths: {'hash': 'gravity'})
    loaded, inputs = cli.prepare(cfg, DataPaths(), tmp_path, '10')
    assert calls == ['10'] and set(loaded) == {'10'}
    assert set(inputs) == {'10', 'model_data'}
    assert not (tmp_path / 'plans/validation_100').exists()
    assert not (tmp_path / 'validation_100').exists()


@pytest.mark.parametrize('sample', ['10', '100'])
def test_dry_run_does_not_prepare_or_calculate(sample, cfg, tmp_path, monkeypatch, capsys):
    import orbit_propagators.__main__ as cli
    monkeypatch.setattr(cli, 'load_config', lambda path: (cfg, DataPaths(), tmp_path))
    def forbidden(*args, **kwargs):
        pytest.fail('Dry run must not prepare data or start calculations')
    monkeypatch.setattr(cli, 'prepare', forbidden)
    monkeypatch.setattr(sys, 'argv', ['orbit_propagators', 'all', '--sample', sample, '--dry-run'])
    cli.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan['sample'] == sample and len(plan['jobs']) == 16
    assert all(job['sample'] == sample for job in plan['jobs'])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('sample', ['10', '100'])
def test_convergence_uses_first_starts_and_all_forces_of_only_one_sample(sample, cfg, tmp_path, monkeypatch):
    import orbit_propagators.convergence as convergence
    calls = []
    def load(root, requested):
        calls.append(requested)
        obs, starts, pairs, manifest = tiny_sample()
        starts = pd.concat([starts, pd.DataFrame({'norad_id': [1], 'start_id': ['later']})])
        return obs, starts, pairs, manifest
    monkeypatch.setattr(convergence, 'load_sample', load)
    monkeypatch.setattr(convergence, 'make_task', lambda model, key, obs, pairs, *args:
                        {'times': pairs.horizon_s.to_numpy(), 'start_id': key})
    monkeypatch.setattr(convergence, 'forecast_task', lambda request:
                        dict(status='ok', states=np.zeros((len(request['times']), 6)), elapsed_seconds=.01))
    class ImmediatePool:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def submit(self, function, request):
            future = Future()
            future.set_result(function(request))
            return future
    monkeypatch.setattr(convergence, 'ProcessPoolExecutor', ImmediatePool)
    result = convergence.run_convergence(cfg, DataPaths(), tmp_path, {'sample': sample}, sample=sample)
    selection = json.loads((tmp_path / 'selection.json').read_text('utf-8'))
    assert calls == [sample]
    assert result['status'] == 'passed' and result['pilot_start_scenarios'] == 20
    assert {row['sample'] for row in selection} == {sample}
    assert {row['scenario'] for row in selection} == set(ablation_scenarios())
    assert {row['start_id'] for row in selection} == {'a', 'b'}


def test_reports_and_resolution_of_100_do_not_use_10(cfg, tmp_path):
    from orbit_propagators.analysis import build_reports, paired_effects
    from test_protocol import sample_frame
    plan = tmp_path / 'plans/validation_100'
    plan.mkdir(parents=True)
    pd.DataFrame({'pair_id': ['p']}).to_parquet(plan / 'pairs.parquet')
    build_reports(cfg, tmp_path, sample='100', studies=('ablation',))
    report = report_directory(tmp_path, 'ablation', '100')
    assert (report / 'coverage.csv').is_file()
    assert not (tmp_path / 'reports/validation_10').exists()
    assert not (tmp_path / 'reports/validation_100/comparison').exists()
    assert json.loads((report / 'analysis_manifest.json').read_text('utf-8'))['sample'] == '100'
    sensitivity = pd.DataFrame(dict(sample=['100', '100'], scenario=['full', 'no_drag'],
        horizon_s=[900., 900.], position_sensitivity_m=[.25, .25], velocity_sensitivity_m_s=[.001, .001]))
    a = sample_frame(); b = a.copy(); b.loc[0, 'predicted_0_si'] += 2.
    effect = paired_effects(a, b, 'no_drag', sensitivity, [0, .25, .5, 72], sample='100')
    assert effect.position_numerical_sensitivity_bound.iloc[0] == .5
    assert not bool(effect.numerically_unresolved_radial_error_m.iloc[0])


def test_notebooks_are_separate_for_both_samples(tmp_path, monkeypatch):
    import orbit_propagators.notebooks as notebooks
    import nbformat
    monkeypatch.setattr(notebooks, '__file__', str(tmp_path / 'orbit_propagators/notebooks.py'))
    config = tmp_path / 'experiment.json'
    original = Path(__file__).resolve().parents[1] / 'experiment.json'
    config.write_text(original.read_text('utf-8'), encoding='utf-8')
    (tmp_path / 'orbit_propagators').mkdir()
    paths = []
    for sample in ('10', '100'):
        paths += notebooks.write_notebooks(config, sample=sample, execute=False)
    assert len(set(paths)) == 4
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        sample = notebook.metadata.orbit_study.sample
        assert path.parent.name == f'validation_{sample}'
        assert f'sample = {sample!r}' in notebook.cells[1].source
        # A kernel started alongside a nested notebook must find the project.
        monkeypatch.chdir(path.parent)
        namespace = {}
        exec(notebook.cells[1].source, namespace)
        assert namespace['PROJECT'] == tmp_path
        assert namespace['report'] == report_directory(tmp_path / 'results/study',
                                                       notebook.metadata.orbit_study.study, sample)
        headings = [cell.source.splitlines()[0] for cell in notebook.cells if cell.cell_type == 'markdown']
        assert [heading[:5] for heading in headings[1:5]] == ['## 1.', '## 2.', '## 3.', '## 4.']
        assert headings[5] == '## Приложение'
        sources = '\n'.join(cell.source for cell in notebook.cells)
        assert 'static.savefig' in sources and "renderer='plotly_mimetype'" in sources
        assert 'show_metric_figures' not in sources
        assert ('plot_force_height' in sources) == (notebook.metadata.orbit_study.study == 'ablation')

        report = namespace['report']
        selection = namespace['root'] / 'plans' / f'validation_{sample}' / 'selection.json'
        selection.parent.mkdir(parents=True, exist_ok=True)
        selection.write_text('{"pairs": 4}', encoding='utf-8')
        report.mkdir(parents=True)
        (report / 'coverage.csv').write_text('model,status\nfull,complete\n', encoding='utf-8')
        (report / 'analysis_manifest.json').write_text(
            '{"status": "complete", "matched_pairs": 4}', encoding='utf-8')
        namespace['build_reports'] = lambda *a, **k: pytest.fail('A saved report should be read directly')
        namespace['load_forecast_groups'] = lambda *a: ([], [], [])
        exec(notebook.cells[2].source, namespace)
        assert namespace['coverage'].model.tolist() == ['full']
        assert namespace['status']['matched_pairs'] == 4
    assert not list((tmp_path / 'notebooks').glob('*.ipynb'))


def test_force_ablation_cell_refreshes_an_already_imported_module(monkeypatch, capsys):
    from orbit_propagators import notebook_plots, notebooks

    last_cell = notebooks._notebook_cells('ablation', '10', 'experiment.json')[-1]
    monkeypatch.delattr(notebook_plots, 'plot_force_ablation')
    with pytest.raises(ImportError):
        exec('from orbit_propagators.notebook_plots import plot_force_ablation', {})
    namespace = {'accelerations': pd.DataFrame(), 'matches': []}
    exec(last_cell.source, namespace)

    assert callable(notebook_plots.plot_force_ablation)
    assert namespace['force_ablation'] is None
    assert capsys.readouterr().out


@pytest.mark.parametrize('command', ['all', 'comparison', 'ablation'])
def test_experiment_requires_explicit_sample_before_any_work(command, monkeypatch):
    import orbit_propagators.__main__ as cli
    monkeypatch.setattr(sys, 'argv', ['orbit_propagators', command])
    monkeypatch.setattr(cli, 'load_config', lambda path: pytest.fail('No work before sample validation'))
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


@pytest.mark.parametrize('sample', ['10', '100'])
def test_pipeline_forwards_sample_and_keeps_logs_separate(sample, cfg, tmp_path, monkeypatch):
    import run_study
    commands = []
    monkeypatch.setattr(run_study, 'load_config', lambda path: (cfg, DataPaths(), tmp_path))
    class FakeChild:
        def __init__(self, command, **kwargs):
            commands.append(command)
            self.stdout = iter(['iteration 1/1\n'])
            if '--junitxml' in command:
                Path(command[command.index('--junitxml') + 1]).write_text('<testsuites/>', encoding='utf-8')
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def wait(self): return 0
    monkeypatch.setattr(run_study.subprocess, 'Popen', FakeChild)
    monkeypatch.setattr(sys, 'argv', ['run_study.py', '--sample', sample])
    run_study.main()
    experiment = commands[-1]
    assert experiment[experiment.index('--sample') + 1] == sample
    assert 'all' in experiment
    scope = tmp_path / f'validation_{sample}'
    assert (scope / 'run.log').read_text('utf-8') == 'iteration 1/1\n'
    assert json.loads((scope / 'study_status.json').read_text('utf-8'))['sample'] == sample
    assert not (tmp_path / 'study_status.json').exists()
    other = '100' if sample == '10' else '10'
    assert not (tmp_path / f'validation_{other}').exists()
