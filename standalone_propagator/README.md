# Earth orbit `propagator`

Независимый исследовательский проект для численного прогнозирования движения
околоземных космических аппаратов. Основная реализация находится в классе
`propagator.Spacecraft`; `propagator.OrekitSpacecraft` используется как
референсная модель.

Проект содержит только распространение орбиты, модели сил, загрузку опорных
EOF/SP3-орбит и диагностические графики. Определение орбиты, оптимизация по
измерениям и выбор измерительных точек намеренно не включены.

## Состав

- `propagator/` - исходный код модели и Orekit baseline;
- `notebooks/` - сравнение с Orekit и ablation-study моделей сил;
- `docs/propagator_guide.md` - руководство, формулы и результаты проверки;
- `docs/propagator_guide.pdf` - версия руководства для распространения;
- `data/` - зафиксированные EGM2008, космическая погода, Orekit data и точные орбиты;
- `tests/` - проверки импорта, интегрирования, Orekit и структуры ноутбуков.

## Установка

Поддерживаемое и проверенное окружение - Python 3.12 и стандартный `venv`.
Conda не требуется.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Все данные моделей уже находятся в проекте. Для первого запуска Orekit не
требуются системный JDK и conda: JDK устанавливается зависимостью `jdk4py`.

## Минимальный пример

```python
import numpy as np

from propagator import ForceSettings, Spacecraft, SpacecraftParameters

spacecraft = Spacecraft(
    parameters=SpacecraftParameters(
        mass_kg=438.0,
        area_m2=1.1,
        drag_coefficient=2.2,
        reflectivity_coefficient=1.3,
    ),
    forces=ForceSettings(gravity_degree=8, gravity_order=8),
)

initial_state = np.array([x, y, z, vx, vy, vz], dtype=float)  # GCRS, SI
times, states = spacecraft.propagate(
    initial_state,
    epoch_seconds=epoch_unix_utc,
    duration_seconds=3 * 3600.0,
    step_seconds=120.0,
)
```

Входной вектор задаётся в GCRS: координаты в метрах, скорости в м/с. Эпоха
задаётся POSIX-временем UTC, продолжительность и шаг выдачи - в секундах.

## Ноутбуки

```powershell
.\.venv\Scripts\jupyter-lab.exe
```

`7_propagator_vs_orekit_six_satellites.ipynb` полностью выполнен 11 августа
2026 года в локальном `.venv` и сохранён с результатами сравнения шести
спутников и benchmark. Второй ноутбук предназначен для отдельного
ablation-эксперимента; по текущему заданию он не запускался, а проверен
статически.

## Проверка

```powershell
.\.venv\Scripts\python.exe -m compileall propagator
.\.venv\Scripts\python.exe -m pytest -q
```

Полная физическая конфигурация и границы применимости приведены в руководстве.
