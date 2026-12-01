"""Выполняемые ноутбуки по сохранённым прогнозам Orekit и dSGP4."""

import os
from pathlib import Path
import sys
from textwrap import dedent


def _notebook_cells(study, sample, config_name):
    from nbformat.v4 import new_code_cell, new_markdown_cell

    from .notebook_plots import HEIGHT_POINT_LIMIT, PAIRED_POINT_LIMIT

    def code(source):
        return new_code_cell(dedent(source).strip())

    title = 'Сравнение Orekit и dSGP4' if study == 'comparison' else 'Абляция моделей сил Orekit'
    cells = [
        new_markdown_cell(
            f'# {title} · {sample} КА\n\n'
            'Ошибки измерены относительно конечного VCM. Внутри одних осей модели '
            'сопоставляются по одним и тем же успешным парам начального и конечного VCM. '
            'Каждый рисунок представлен в Matplotlib и Plotly.'),
        code(f"""
            from pathlib import Path
            import importlib
            import json
            import sys
            from io import BytesIO

            import matplotlib.pyplot as plt
            import pandas as pd
            from IPython.display import Image, display

            cwd = Path.cwd().resolve()
            PROJECT = next((candidate for parent in (cwd, *cwd.parents)
                            for candidate in (parent, parent / 'orekit_propagator')
                            if (candidate / 'experiment.json').is_file()
                            and (candidate / 'orbit_propagators').is_dir()), None)
            if PROJECT is None:
                raise FileNotFoundError('Запустите ядро из проекта orekit_propagator или его подкаталога.')
            sys.path.insert(0, str(PROJECT))
            from orbit_propagators.analysis import build_reports
            from orbit_propagators.config import load_config
            from orbit_propagators.planning import report_directory
            from orbit_propagators import notebook_plots
            importlib.reload(notebook_plots)
            from orbit_propagators.notebook_plots import (
                LABELS, load_forecast_groups, load_forecast_times, plot_appendix_height,
                plot_height, plot_horizon, plot_paired, plot_tradeoff,
            )

            cfg, paths, root = load_config(PROJECT / {config_name!r})
            study = {study!r}
            sample = {sample!r}
            report = report_directory(root, study, sample)
            ALTITUDE_MODE = 'arc_mean'  # Также можно выбрать 'arc_median' или 'satellite_median'.

            def show(static, interactive):
                with BytesIO() as image:
                    static.savefig(image, format='png', dpi=105, bbox_inches='tight')
                    display(Image(data=image.getvalue()))
                plt.close(static)
                interactive.show(renderer='plotly_mimetype')
        """),
        code("""
            if not all((report / name).is_file() for name in ('coverage.csv', 'analysis_manifest.json')):
                build_reports(cfg, root, sample=sample, studies=(study,))
            coverage = pd.read_csv(report / 'coverage.csv')
            status = json.loads((report / 'analysis_manifest.json').read_text('utf-8'))
            groups, matches, pending = load_forecast_groups(
                cfg, root, report, paths.vcm, study, sample, ALTITUDE_MODE)
            if not groups:
                print('Разделы 1–4 заполнятся, когда появятся общие успешные пары VCM.')
            for title, pairs, models in groups:
                group_label = title or 'Orekit и dSGP4'
                print(f'{group_label} · {len(pairs):,} общих пар VCM · {pairs.norad_id.nunique()} КА')
            if pending:
                print('Без общих успешных пар:', ', '.join(LABELS.get(name, name) for name in pending))
        """),
        new_markdown_cell(
            '## 1. Как ошибка зависит от горизонта прогноза?\n\n'
            'Горизонт показан в линейной шкале, ошибка — в логарифмической. '
            'Для горизонта $h$ квантили рассчитаны по всем парам между $h/\\sqrt{2}$ '
            'и $h\\sqrt{2}$. В окне требуется не менее 25 пар.'),
        code("""
            for group, pairs, models in groups:
                show(*plot_horizon(group, pairs, models))
        """),
        new_markdown_cell(
            '## 2. Как отличаются ошибки двух моделей на одних парах?\n\n'
            'По X отложена ошибка полной модели Orekit, по логарифмической оси Y — '
            'ошибка dSGP4 или сценария абляции. '
            'Окно содержит 5% пар, отсортированных по ошибке базы, и при наличии данных минимум 25 пар. '
            'Кривая проходит через медианы X и Y, полоса показывает P25–P75 сравниваемой ошибки. '
            'Цвет точки соответствует высоте дуги в километрах. Matplotlib показывает все пары, '
            f'Plotly — до {PAIRED_POINT_LIMIT} случайно выбранных пар с фиксированным seed. '
            'Квантили учитывают все пары. Нулевые значения по Y не отображаются на логарифмической шкале. '
            'При наведении в Plotly видны высота, горизонт прогноза и время расчёта обеих моделей.'),
        code("""
            times = load_forecast_times(cfg, root, study, sample) if matches else {}
            for pairs, models in matches:
                show(*plot_paired(pairs, models, times))
        """),
        new_markdown_cell(
            '## 3. Как ошибка зависит от высоты?\n\n'
            'Медиана и P25–P75 рассчитаны в скользящем окне шириной 400 км с минимумом 25 пар. '
            'Цвет точки соответствует высоте дуги, указанной по Y. Matplotlib показывает все пары '
            f'выбранных горизонтов, Plotly — до {HEIGHT_POINT_LIMIT} точек на панель с равной квотой для моделей. '
            'Группы горизонтов в этом и следующем разделе: [1, 6], [12, 24] и (24, 72] ч.'),
        code("""
            for group, pairs, models in groups:
                for figures in plot_height(group, pairs, models, ALTITUDE_MODE):
                    show(*figures)
        """),
        new_markdown_cell(
            '## 4. Сколько времени стоит точность?\n\n'
            'Точка показывает медиану времени и медиану ошибки, усы по каждой оси показывают P25–P75. '
            'В каждой группе горизонт определяет отбор пар. Время учтено один раз на старт '
            'и соответствует сохранённому запуску для всех целей дуги. '
            'Для dSGP4 это время включает подгонку начального состояния. '
            'Каждая успешная пара имеет один вес в статистике ошибок.'),
        code("""
            for group, pairs, models in groups:
                for figures in plot_tradeoff(group, pairs, models, times):
                    show(*figures)
        """),
        new_markdown_cell(
            '## Приложение\n\n'
            '### Распределение модулей ошибок по высоте\n\n'
            'Показаны нормы ошибок положения и скорости и абсолютные значения компонент положения '
            'в системе RTN конечного VCM. Положение и компоненты даны в метрах, скорость в м/с.'),
        code("""
            for group, pairs, models in groups:
                for figures in plot_appendix_height(
                        group, pairs, models, ALTITUDE_MODE, cfg['horizon_edges_hours']):
                    show(*figures)
        """),
    ]
    if study == 'ablation':
        cells.extend([
            new_markdown_cell(
                '### Модули ускорений по высоте\n\n'
                'Ускорения рассчитаны в каждом начальном состоянии VCM с его коэффициентами BC и SRP. '
                'Высота равна геоцентрическому расстоянию за вычетом 6378,1363 км. '
                'На первом графике все силы полной модели показаны на общих осях по модулю '
                'удельной силы (ускорения). Центральное притяжение Земли и нецентральная часть EGM2008 '
                'показаны отдельными кривыми. Следующие графики подробнее показывают усечения EGM2008 '
                'и отдельные возмущения, включая вариант с экспоненциальной атмосферой. '
                'Медианы и P25–P75 рассчитаны в окне 400 км при наличии хотя бы 8 стартов.'),
            code("""
                from orbit_propagators.force_analysis import initial_force_accelerations
                from orbit_propagators.notebook_plots import plot_force_height

                starts = pd.read_parquet(root / 'plans' / f'validation_{sample}' / 'starts.parquet')
                accelerations = initial_force_accelerations(
                    paths, starts, sample, scenarios=cfg['ablation']['scenarios'])
                for figures in plot_force_height(accelerations):
                    show(*figures)
            """),
            new_markdown_cell(
                '### Сила и ошибка положения при её отключении\n\n'
                'По X — модуль ускорения от силы в начальном VCM. Интервалы ускорения общие для трёх '
                'групп горизонтов каждой силы. Нулевое ускорение образует отдельную группу. '
                'Под интервалом указана его медиана ускорения.\n\n'
                'По Y — изменение нормы векторной ошибки положения относительно полной модели, '
                '$\\|\\Delta r_{\\mathrm{off}}\\| - \\|\\Delta r_{\\mathrm{full}}\\|$. '
                'Положительное значение означает ухудшение прогноза. '
                'Внутри каждой группы горизонтов вклад одного старта представлен медианой парных изменений. '
                'В интервале ускорения требуется не менее 12 стартов. Шкала Y симметрично-логарифмическая, '
                'с линейной областью от −1 до +1 м. В Plotly при наведении показаны также медианы '
                'абсолютных ошибок обеих моделей.'),
            code("""
                from importlib import reload
                from orbit_propagators import notebook_plots

                force_ablation = reload(notebook_plots).plot_force_ablation(accelerations, matches)
                if force_ablation is not None:
                    show(*force_ablation)
                else:
                    print('Нет общих пар для одиночных отключений сил.')
            """),
        ])
    return cells


def write_notebooks(config_path: Path, *, execute: bool = True, sample: str | None = None,
                    studies: tuple[str, ...] = ('comparison', 'ablation')) -> list[Path]:
    import nbformat as nbf
    from nbclient import NotebookClient
    from jupyter_client import KernelManager

    from .config import load_config

    _, _, root = load_config(config_path)
    project = Path(__file__).resolve().parents[1]
    config_name = str(config_path.relative_to(project))
    sample = sample or '10'
    if sample not in ('10', '100'):
        raise ValueError('Supported samples are 10 and 100')
    notebook_output = project / 'notebooks' / f'validation_{sample}'
    notebook_output.mkdir(parents=True, exist_ok=True)
    result = []
    for study in studies:
        if study not in ('comparison', 'ablation'):
            raise ValueError(f'Unknown study: {study}')
        notebook = nbf.v4.new_notebook(
            cells=_notebook_cells(study, sample, config_name),
            metadata=dict(
                kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                language_info=dict(name='python', version=sys.version.split()[0]),
                orbit_study=dict(sample=sample, study=study),
            ),
        )
        target = notebook_output / f'{study}_ru.ipynb'
        if execute:
            runtime = root / 'notebook_runtime' / f'validation_{sample}'
            runtime.mkdir(parents=True, exist_ok=True)
            manager = KernelManager(kernel_name='python3', connection_file=str(runtime / f'{study}_kernel.json'))
            manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
            client = NotebookClient(notebook, timeout=600, resources={'metadata': {'path': str(notebook_output)}},
                                    kernel_name='python3', km=manager)
            try:
                client.execute(env={**os.environ, 'IPYTHONDIR': str(runtime / 'ipython'),
                                    'PYTHONIOENCODING': 'utf-8'})
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
        nbf.write(notebook, target)
        result.append(target)
    return result
