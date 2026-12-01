"""Два выполняемых русских ноутбука читают сохранённые части, без пересчёта орбит."""
from __future__ import annotations
from pathlib import Path
import sys
import os


def forecast_visualization_cells(study: str):
    from nbformat.v4 import new_code_cell, new_markdown_cell

    shared = """from io import BytesIO
from orbit_propagators.altitude_analysis import (DEFAULT_ALTITUDE_EDGES_KM,
    ablation_comparisons, load_altitude_comparison, plot_altitude_distributions)
from orbit_propagators.plotting import (
    FORECAST_ERROR_PLOTS, plot_continuous_error_growth, plot_continuous_error_growth_interactive)
import matplotlib.pyplot as plt

ALTITUDE_MODE = 'arc_mean'  # 'arc_median', 'satellite_median'
ALTITUDE_EDGES_KM = DEFAULT_ALTITUDE_EDGES_KM
ALTITUDE_HORIZON_WINDOWS_HOURS = None  # например, [(1, 4), (8, 16), (32, 72)]
ROLLING_WINDOW_OCTAVES = 1.0
ROLLING_MINIMUM_PAIRS = 25
NORM_METRICS = ('position_error_m', 'velocity_error_m_s')
RTN_METRICS = ('radial_error_m', 'along_track_error_m', 'cross_track_error_m')
metrics = tuple(FORECAST_ERROR_PLOTS)

def show_forecast_figure(fig):
    with BytesIO() as image:
        fig.savefig(image, format='png', dpi=105, bbox_inches='tight')
        display(Image(data=image.getvalue()))
    plt.close(fig)

def show_forecast_errors(selected_metrics):
    for heading, pairs, models in forecast_sets:
        if heading:
            display(Markdown(heading))
        for metric in selected_metrics:
            show_forecast_figure(plot_altitude_distributions(
                pairs, models, cfg, metric, ALTITUDE_MODE, ALTITUDE_EDGES_KM, ALTITUDE_HORIZON_WINDOWS_HOURS))
        show_forecast_figure(plot_continuous_error_growth(
            pairs, models, cfg, window_octaves=ROLLING_WINDOW_OCTAVES,
            minimum_pairs=ROLLING_MINIMUM_PAIRS, metrics=selected_metrics))
        interactive = plot_continuous_error_growth_interactive(
            pairs, models, cfg, window_octaves=ROLLING_WINDOW_OCTAVES,
            minimum_pairs=ROLLING_MINIMUM_PAIRS, metrics=selected_metrics)
        interactive.show(renderer='plotly_mimetype')
"""
    if study == 'comparison':
        load = """
pairs, models = load_altitude_comparison(report, paths.vcm, sample, ALTITUDE_MODE, metrics)
forecast_sets = [('', pairs, models)] if not pairs.empty else []
if not forecast_sets:
    print('Общие успешные пары пока отсутствуют.')
"""
    else:
        load = """
ABLATION_SCENARIOS = None  # все сценарии или, например, ['no_drag', 'gravity_20x20']
available_scenarios = [name for name in cfg['ablation']['scenarios'] if name != 'full']
scenarios = available_scenarios if ABLATION_SCENARIOS is None else ABLATION_SCENARIOS
if set(scenarios) - set(available_scenarios):
    raise ValueError('Неизвестный сценарий абляции. Проверьте ABLATION_SCENARIOS.')

forecast_sets = []
rendered = set()
for name, pairs, models, partial in ablation_comparisons(
        root, report, paths.vcm, sample, scenarios, ALTITUDE_MODE, metrics):
    rendered.add(name)
    suffix = ' · расчёт выполнен частично' if partial else ''
    heading = f'### full и {name} · {len(pairs):,} общих пар{suffix}'
    forecast_sets.append((heading, pairs, models))
pending = [name for name in scenarios if name not in rendered]
if pending:
    print('Пока нет сохранённых общих успешных пар для:', ', '.join(pending))
"""
    heading = '## Нормы ошибок прогноза по высоте и горизонту\n\n'
    if study == 'ablation':
        heading += ('Каждый набор сравнивает полную модель с одним сценарием на их общих '
                    'успешных парах VCM.\n\n')
    heading += (
        'На графиках ошибок по высоте панели идут вниз по левому столбцу, затем вниз по правому. '
        'Горизонт (32, 72] ч занимает всю нижнюю строку. Ящики показывают P25–P75, усы — P5–P95. '
        'Высота по умолчанию усредняется по времени от начального до конечного VCM.\n\n'
        'На исходных горизонтах линии показывают скользящую медиану, полосы — P25–P75. '
        'При ширине окна в одну октаву для горизонта h используются точки от h/√2 до h·√2. '
        'В интерактивной версии фоновые точки прорежены. Кривые рассчитаны по всем парам.')
    main = [new_markdown_cell(heading), new_code_cell(shared + load + '\nshow_forecast_errors(NORM_METRICS)')]
    appendix = [
        new_markdown_cell('### Знаковые компоненты ошибок RTN\n\n'
                          'Радиальная, продольная и нормальная компоненты сохраняют знак.'),
        new_code_cell("if forecast_sets:\n    show_forecast_errors(RTN_METRICS)\n"
                      "else:\n    print('Общие успешные пары пока отсутствуют.')")
    ]
    for cell in (main[1], appendix[1]):
        cell.metadata['forecast_figures'] = True
    return main, appendix


def force_visualization_cells():
    from nbformat.v4 import new_code_cell, new_markdown_cell

    heading = new_markdown_cell('## Ускорения выключаемых возмущений по высоте\n\n'
        'Модели сил полной конфигурации Orekit вычисляются в начальном состоянии каждой дуги VCM. '
        'По оси высоты используется расстояние до центра Земли минус 6378,1363 км в той же эпохе. '
        'Показывается модуль мгновенного ускорения в м/с², с коэффициентами BC, SRP и погодой соответствующего VCM. '
        'Для Солнца и Луны это дифференциальное ускорение относительно центра Земли. '
        'Для каждого интервала приведены медиана, P5–P95 и число стартов и КА. '
        'На общей оси точки и линии показывают медианы, вертикальные отрезки — P5–P95. '
        'Маркеры внутри интервала слегка разнесены по горизонтали. Шкала Y включает нулевые ускорения. '
        'Вклад в итоговую ошибку траектории '
        'оценивается отдельно сравнением прогнозов full и сценария абляции.')
    plots = new_code_cell("from orbit_propagators.force_analysis import (FORCE_LABELS, force_by_altitude,\n"
        "    initial_force_accelerations, plot_force_by_altitude)\n"
        "starts = pd.read_parquet(root / 'plans' / f'validation_{sample}' / 'starts.parquet')\n"
        "force_accelerations = initial_force_accelerations(paths, starts, sample)\n"
        "force_summary = force_by_altitude(force_accelerations, ALTITUDE_EDGES_KM)\n"
        "show_forecast_figure(plot_force_by_altitude(force_summary))\n"
        "coverage_by_height = force_summary[['altitude_km', 'starts', 'spacecraft']].drop_duplicates()\n"
        "display(coverage_by_height.rename(columns={'altitude_km': 'Высота, км', 'starts': 'Старты', 'spacecraft': 'КА'}))\n"
        "display(Markdown('**Медианные ускорения, м/с²**'))\n"
        "force_medians = force_summary.pivot(index='force', columns='altitude_km', values='median_m_s2')\n"
        "force_medians = force_medians.reindex(index=list(FORCE_LABELS.values()), columns=coverage_by_height.altitude_km)\n"
        "display(force_medians.map(lambda value: f'{value:.2e}', na_action='ignore').fillna('—'))")
    plots.metadata['forecast_figures'] = True
    return [heading, plots]


def tradeoff_visualization_cells(study: str):
    from nbformat.v4 import new_code_cell, new_markdown_cell

    heading = ('## Время расчёта и точность прогноза\n\n'
               'Для Orekit время прогноза на горизонт $h$ оценивается как $t(h)=Th/H$, где $T$ — '
               'измеренное время всей дуги, а $H$ — её максимальный горизонт. '
               'По оси X показано $t(h)/h = T/H$. ')
    if study == 'comparison':
        heading += ('Для dSGP4 используется $T/h$, где $T$ включает подбор элементов '
                    'и вычисления на всех эпохах дуги. ')
    heading += ('Меньше по X означает меньше секунд расчёта на секунду прогноза.\n\n'
               'В бинах горизонта показаны медианы и усы P25–P75 по обеим осям. '
               'На скользящих графиках медиана и квартильные границы обеих координат '
               'рассчитываются в каждом окне по горизонту. '
               'По умолчанию окно охватывает от $h/\\sqrt{2}$ до $h\\sqrt{2}$ и содержит минимум 25 пар. '
               'Линии показывают медианы. Горизонтальная полоса P25–P75 показывает разброс времени, '
               'вертикальная — разброс ошибки. '
               'Линии идут по возрастанию горизонта. Статические версии сохраняются в PNG, PDF и SVG. '
               'Цвет обозначает модель. На графиках по бинам форма маркера обозначает интервал горизонта. '
               'Для семи интервалов от 0,5 до 72 ч порядок такой: треугольник, квадрат, пятиугольник, '
               'шестиугольник, лучи, пятиконечная и шестиконечная звёзды. Два более ранних интервала '
               'обозначены заполненным и контурным кругами. Интервалы без данных пропускаются.')
    if study == 'ablation':
        heading += ('\n\nЗавершённые сценарии сравниваются на общих успешных парах с измеренным временем. '
                    'Пунктир текущего сценария использует доступную ему часть этой выборки. '
                    'Модели отдельных возмущений и усечения поля EGM2008 показаны отдельно. '
                    'Базовая кривая `full` с полем 70×70 общая для обеих групп. '
                    'Экспоненциальная атмосфера показана в группе возмущений.')
    else:
        heading += '\n\nOrekit и dSGP4 сравниваются на общих успешных парах с измеренным временем.'
    plots = new_code_cell("from IPython.display import Image, Markdown, display\n"
        "import matplotlib.pyplot as plt\n"
        "from orbit_propagators.plotting import save_figure\n"
        "from orbit_propagators.tradeoff import (METRICS, load_tradeoff, plot_tradeoff_interactive,\n"
        "    plot_tradeoff_static, tradeoff_plot_groups)\n"
        "\n"
        "tradeoff, rolling_tradeoff, pending_tradeoff = load_tradeoff(\n"
        "    cfg, root, study, sample, window_octaves=ROLLING_WINDOW_OCTAVES,\n"
        "    minimum_pairs=ROLLING_MINIMUM_PAIRS)\n"
        "if pending_tradeoff:\n"
        "    print('Пока нет сопоставимых сохранённых измерений:', ', '.join(pending_tradeoff))\n"
        "if not tradeoff.empty:\n"
        "    for group_id, title, group in tradeoff_plot_groups(tradeoff, study):\n"
        "        if title:\n"
        "            display(Markdown(f'### {title}'))\n"
        "            if group.empty or group.model.eq('full').all():\n"
        "                print('Пока нет сопоставимых измерений для вариантов этой группы.')\n"
        "                continue\n"
        "        output = report / 'tradeoff' / group_id\n"
        "        output.mkdir(parents=True, exist_ok=True)\n"
        "        curves = (rolling_tradeoff.loc[rolling_tradeoff.model.isin(group.model)]\n"
        "                  if not rolling_tradeoff.empty else rolling_tradeoff)\n"
        "        for rolling, table in [(False, group), (True, curves)]:\n"
        "            if table.empty or (rolling and title and table.model.eq('full').all()):\n"
        "                continue\n"
        "            for metric in METRICS:\n"
        "                interactive = plot_tradeoff_interactive(table, metric, group_title=title, rolling=rolling)\n"
        "                interactive.show(renderer='plotly_mimetype')\n"
        "                static = plot_tradeoff_static(table, metric, group_title=title, rolling=rolling)\n"
        "                suffix = '_rolling' if rolling else ''\n"
        "                target = output / f'{metric}{suffix}.png'\n"
        "                save_figure(static, target)\n"
        "                plt.close(static)\n"
        "                display(Image(filename=str(target)))")
    return [new_markdown_cell(heading), plots]


def organize_notebook_cells(cells, study: str):
    from nbformat.v4 import new_markdown_cell

    main, details = forecast_visualization_cells(study)
    distributions, convergence = cells[5:8], cells[3:5]
    published = [*cells[:3], *main]
    appendix = [new_markdown_cell('## Приложение'), *details]
    if study == 'ablation':
        published.extend(distributions)
        published.extend(force_visualization_cells())
    else:
        appendix.extend(distributions)
    published.extend(tradeoff_visualization_cells(study))
    return [*published, cells[10], *appendix, *convergence, *cells[8:10], cells[11]]


def write_notebooks(config_path: Path, *, execute: bool = True, sample: str | None = None,
                    studies: tuple[str, ...] = ('comparison', 'ablation')) -> list[Path]:
    import nbformat as nbf
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from .config import load_config
    cfg,paths,root=load_config(config_path)
    project=Path(__file__).resolve().parents[1]
    result=[]
    # The original notebook links now always refer to the 10-spacecraft study.
    # Explicit 100-spacecraft notebooks stay in their own directory.
    scoped_sample=sample or '10'
    if scoped_sample not in ('10','100'):
        raise ValueError('Supported samples are 10 and 100')
    for study in studies:
        title='Сравнение Orekit и dSGP4' if study=='comparison' else 'Абляция сил Orekit'
        sample=scoped_sample
        notebook=nbf.v4.new_notebook()
        notebook.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
        notebook.metadata.language_info=dict(name='python',version=sys.version.split()[0])
        notebook.metadata['orbit_study']=dict(sample=sample,study=study)
        notebook.cells=[nbf.v4.new_markdown_cell(f'# {title} — {sample} КА\n\n'
            'Этот ноутбук анализирует зафиксированные результаты из единого experiment.json. '
            'Явный статус ниже определяет полноту серии. Пустые результаты не заменяются демонстрационными данными.'),
            nbf.v4.new_code_cell("from pathlib import Path\nimport sys, json, importlib\nimport pandas as pd\n"
                "from IPython.display import display, Markdown, Image\n"
                "_cwd = Path.cwd().resolve()\n"
                "PROJECT = next((candidate for parent in (_cwd, *_cwd.parents)\n"
                "                for candidate in (parent, parent / 'orekit_propagator')\n"
                "                if (candidate / 'experiment.json').is_file()\n"
                "                and (candidate / 'orbit_propagators').is_dir()), None)\n"
                "if PROJECT is None:\n"
                "    raise FileNotFoundError('Откройте ноутбук из каталога проекта orekit_propagator или его подкаталогов.')\n"
                "sys.path.insert(0, str(PROJECT))\n"
                "from orbit_propagators.config import load_config\n"
                "import orbit_propagators.planning as _planning\n"
                "importlib.reload(_planning)\n"
                "import orbit_propagators.plotting as _plotting\n"
                "import orbit_propagators.analysis as _analysis\n"
                "importlib.reload(_plotting)\nimportlib.reload(_analysis)\n"
                "build_reports = _analysis.build_reports\n"
                "METRIC_GROUPS = _analysis.METRIC_GROUPS\n"
                "def show_metric_figures(folder):\n"
                "    for group_title, metrics in METRIC_GROUPS:\n"
                "        display(Markdown('### ' + group_title))\n"
                "        for metric, label in metrics.items():\n"
                "            display(Markdown('#### ' + label))\n"
                "            figure = folder / f'{metric}.png'\n"
                "            if figure.exists():\n"
                "                display(Image(filename=str(figure)))\n"
                "            else:\n"
                "                print('Для этой величины пока нет рассчитанного распределения.')\n"
                "from orbit_propagators.planning import report_directory, pilot_directory\n"
                f"cfg, paths, root = load_config(PROJECT / {str(config_path.relative_to(project))!r})\n"
                "# Шкалы новых графиков. Для применения к сохранённым распределениям включите пересборку ниже.\n"
                "NORM_SCALE = 'log'       # 'log' или 'linear'\n"
                "SIGNED_SCALE = 'symlog'  # 'symlog' или 'linear'\n"
                "cfg['plotting'] = dict(norm_scale=NORM_SCALE, signed_scale=SIGNED_SCALE,\n"
                "                       position_linthresh_m=1., velocity_linthresh_m_s=.001)\n"
                f"study = {study!r}\nsample = {sample!r}\n"
                f"scoped_sample = {scoped_sample!r}\n"
                "report = report_directory(root, study, scoped_sample)\n"
                "print(f'Выборка: {sample} КА; анализ: {study}')\n"
                "print('Результаты:', root / f'validation_{sample}')\n"
                "print('Интерпретатор:', sys.version)\nprint('Конфигурация:', json.dumps(cfg, ensure_ascii=False, indent=2))"),
            nbf.v4.new_code_cell("# Установите True, чтобы заново построить сводку и сохранить графики отчёта.\n"
                "REBUILD_REPORT = False\n"
                "selection = json.loads((root / 'plans' / f'validation_{sample}' / 'selection.json').read_text('utf-8'))\n"
                "display(pd.DataFrame([selection]))\n"
                "if REBUILD_REPORT or not all((report / name).is_file() for name in ('coverage.csv', 'analysis_manifest.json')):\n"
                "    print('Пересборка отчёта: чтение частей и экспорт графиков в PNG, PDF и SVG.', flush=True)\n"
                "    build_reports(cfg, root, sample=scoped_sample, studies=(study,))\n"
                "coverage = pd.read_csv(report / 'coverage.csv')\ndisplay(coverage)\n"
                "status = json.loads((report / 'analysis_manifest.json').read_text('utf-8'))\n"
                "print('Статус серии:', status['status'], '; общих успешных пар:', status['matched_pairs'])"),
            nbf.v4.new_markdown_cell('## Численная сходимость\n\nПилот использует первый выбранный старт каждого КА. '
                'Требуемые пределы чувствительности: 1 м и 0.001 м/с. Максимальный шаг последовательно делится пополам.'),
            nbf.v4.new_code_cell("pilot = pilot_directory(root, sample) if scoped_sample else root / 'pilot'\n"
                "if (pilot / 'convergence.json').exists():\n"
                "    convergence = json.loads((pilot / 'convergence.json').read_text('utf-8'))\n"
                "    display(pd.DataFrame(convergence['levels']))\n"
                "elif (pilot / 'status.json').exists():\n"
                "    print('Пилот продолжается:', (pilot / 'status.json').read_text('utf-8'))\n"
                "else:\n    print('Пилот ещё не завершён.')"),
            nbf.v4.new_markdown_cell('## Распределения невязок и метрики\n\n'
                'Сравнение проводится на одинаковых успешных парах. Каждая пара имеет равный вес; '
                'подписанные компоненты вычисляются в RTN конечного VCM. Нормы скорости и разность модулей сохраняются раздельно. '
                'Порядок графиков: R, T, N, ‖v_прогноз‖−‖v_VCM‖; затем |R|, |T|, |N|, ‖Δr‖, ‖Δv‖. '
                'Модули компонент берутся для каждой пары перед вычислением квантилей. '
                'Ящики показывают P25–P75 и медиану, усы — P5–P95. Отдельные точки рисуются только в группах меньше 10 пар; '
                'число учтённых пар указано над каждой группой. Нормы ошибок используют log; знаковые компоненты — symlog '
                '(линейная область ±1 м или ±0.001 м/с около нуля). Нули на графиках норм сохраняются через symlog. '
                'В первой ячейке можно выбрать линейные шкалы. Графики короткой проверки находятся отдельно в results/checks.'),
            nbf.v4.new_code_cell("print(f'Графики полной серии validation_{sample}; каталог: {report}')\n"
                "if status['status'] != 'complete':\n"
                "    print('СЕРИЯ НЕ ЗАВЕРШЕНА. Смотрите ожидающие пары в таблице покрытия выше.')\n"
                "if study == 'comparison' and coverage.status.eq('requires_recalculation').any():\n"
                "    print('requires_recalculation: старые результаты dSGP4 требуют пересчёта после исправления времени и подбора. '\n"
                "          'Используйте прежнюю команду run -Sample ' + sample + ' -Model dsgp4.')"),
            nbf.v4.new_code_cell("summary_path = report / 'summary.csv'\n"
                "if summary_path.exists():\n"
                "    summary = pd.read_csv(summary_path)\n"
                "    display(summary.loc[summary.bin_index.eq(-1)])\n"
                "    display(summary.loc[summary.metric.eq('position_error_m')])\n"
                "    show_metric_figures(report / 'figures')\n"
                "    print('Для отчёта: рядом с каждым PNG сохранены PDF и SVG.')\n"
                "else:\n"
                "    print('Общее пересечение моделей пока не рассчитано. Итоговые распределения появятся после завершения серии.')\n"
                "    show_metric_figures(report / 'figures')\n"
                "growth_path = report / 'error_growth.png'\n"
                "if study == 'comparison' and growth_path.exists():\n"
                "    display(Markdown('### Дополнительно: рост основной ошибки — медиана и P25–P75'))\n"
                "    display(Image(filename=str(growth_path)))\n"
                "    display(Markdown('Полосы показывают центральные 50% пар, а не доверительные интервалы.'))"),
            nbf.v4.new_markdown_cell('## Парные изменения относительно полной модели' if study=='ablation' else '## Покрытие и исключения'),
            nbf.v4.new_code_cell("changes_path = report / 'paired_change_summary.csv'\n"
                "if changes_path.exists():\n"
                "    display(pd.read_csv(changes_path))\n"
                "    display(Markdown('Для модулей показано |e_сценарий| − |e_full|; это изменение может быть отрицательным.'))\n"
                "    show_metric_figures(report / 'paired_change_figures')\n"
                "for exclusion in sorted(report.glob('*_exclusions.csv')):\n"
                "    table = pd.read_csv(exclusion)\n"
                "    print(exclusion.name, ':', len(table), 'исключённых пар')\n"
                "    if len(table):\n        display(table.groupby(['status','reason_code'],dropna=False).size().rename('pairs').reset_index())"),
            nbf.v4.new_markdown_cell('## Интерпретация\n\n'
                'VCM — опорные оценки, а не истинная траектория. Повторяющиеся прогнозы зависимы; '
                'состав КА меняется с горизонтом. B* причинен по эпохе TLE, но дата публикации в зеркале неизвестна. '
                'Пилотная численная чувствительность является эмпирической оценкой. '
                'Параметры и диагностические отказы сохранены в частях расчёта, версии и хеши — в манифестах.'),
            nbf.v4.new_code_cell("print((report / 'report_ru.md').read_text('utf-8').split('## Файлы результатов')[0])")]
        notebook.cells = organize_notebook_cells(notebook.cells, study)
        notebook_output=project/'notebooks'
        if scoped_sample:
            notebook_output=notebook_output/f'validation_{sample}'
        notebook_output.mkdir(parents=True,exist_ok=True)
        target=notebook_output/f'{study}_ru.ipynb'
        if execute:
            runtime=root/'notebook_runtime'
            if scoped_sample:
                runtime=runtime/f'validation_{sample}'
            runtime.mkdir(parents=True,exist_ok=True)
            manager=KernelManager(kernel_name='python3',connection_file=str(runtime/f'{study}_kernel.json'))
            manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
            client=NotebookClient(notebook,timeout=600,resources={'metadata':{'path':str(notebook_output)}},
                kernel_name='python3',km=manager)
            try:
                client.execute(env={**os.environ,'IPYTHONDIR':str(runtime/'ipython'),
                                    'PYTHONIOENCODING':'utf-8'})
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
        nbf.write(notebook,target)
        if sample=='10':
            # Keep existing links useful, with identical executed outputs.
            nbf.write(notebook,project/'notebooks'/f'{study}_ru.ipynb')
        result.append(target)
    return result
