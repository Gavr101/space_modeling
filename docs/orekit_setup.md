# Настройка Orekit baseline через `.venv`

Проект использует `orekit-jpype`, чтобы запускать Orekit из обычного Python
virtual environment без conda. На Windows JVM берётся из `jdk4py`.

## Создание окружения

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Проверка JVM:

```powershell
.\.venv\Scripts\python.exe -c "import os, jdk4py; os.environ['JAVA_HOME']=str(jdk4py.JAVA_HOME); import orekit_jpype as orekit; orekit.initVM(); print('Orekit VM started')"
```

## Jupyter kernel

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name space-modeling-venv --display-name "space-modeling (.venv)"
```

## Данные Orekit

Полный baseline использует локальный cache `data/cache`. В нём должны лежать:

* `egm2008.gfc` - поле гравитации EGM2008;
* `orekit-data-unpacked/orekit-data-main` - официальный набор `orekit-data`;
* `orekit-data-main.zip` - архив, из которого распакован каталог выше.

Команды для восстановления `orekit-data`:

```powershell
Invoke-WebRequest -Uri "https://gitlab.orekit.org/orekit/orekit-data/-/archive/main/orekit-data-main.zip" -OutFile "data\cache\orekit-data-main.zip"
Expand-Archive -Path "data\cache\orekit-data-main.zip" -DestinationPath "data\cache\orekit-data-unpacked" -Force
```

Проверка полного подключения:

```powershell
.\.venv\Scripts\python.exe -c "import numpy as np; from propagator import ForceSettings, OrekitSpacecraft; s=OrekitSpacecraft(forces=ForceSettings(solar_radiation_pressure=True, earth_radiation_model=True, tide_model=True)); t,x=s.propagate(np.array([7000e3,0,0,0,7500,1000.0]), epoch_seconds=1609459200.0, duration_seconds=120.0, step_seconds=60.0); print(x.shape, s.capability_warnings)"
```

Ожидаемый результат: форма `(3, 6)` и пустой список предупреждений.

## Ограничения baseline

`OrekitSpacecraft` работает без conda и без системного Java. Если часть данных
удалена из `data/cache`, класс продолжит расчёт с доступными силами и заполнит
`capability_warnings` конкретной причиной отключения модели.

VCM-эксперименты используют закреплённую Java 21 из jdk4py, явный путь JVM
и изолированный рабочий процесс. Аварийное завершение рабочего процесса
останавливает сценарий и сохраняет checkpoint; его нельзя записывать как
непригодность VCM. Сведения о воспроизводимых проверках приведены в
`docs/orekit_vcm_experiments.md`.
