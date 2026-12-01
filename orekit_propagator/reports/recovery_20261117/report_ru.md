# Восстановление экспериментов 17 ноября 2026 года

| Серия | Стартов на модель/сценарий | Пар на модель/сценарий | Результат |
|---|---:|---:|---|
| Сравнение на 100 КА: Orekit и dSGP4 | 14 118 | 218 074 | Обе модели завершены, исключений нет |
| Абляция на 10 КА: 10 сценариев Orekit | 1186 | 11 917 | Все сценарии завершены, исключений нет |

Все 111 тестов пройдены. Три итоговых ноутбука выполнены: в каждом по 7 ячеек
кода, ошибок нет. Корневые копии ноутбуков 10 КА совпадают с соответствующими
ноутбуками validation_10. Повтор сравнения на 100 КА завершён с кодом 0 при
запрете подачи новых численных задач.

Абляция на 10 КА была завершена до восстановления: предупреждение IPKernelApp сообщало о TCP-соединении Jupyter, а не об ошибке ячеек.

Сравнение на 100 КА остановилось при атомарной замене status.json: Windows вернула WinError 5. Конкретный источник отказа по журналу не установлен. Трассировка старой записи и неполный манифест согласуются с работой старого процесса после обновления файлов. Новый процесс использует существующую запись с повторными попытками; сбой индикатора статуса не прерывает расчёт.

В среде восстановления PowerShell-скрипты запрещены, поэтому использован эквивалентный запуск модуля Python без изменения политики Windows. После окончания расчётов ограничение локальных соединений остановило запуск Jupyter; выполнение ноутбуков завершено вне ограниченной среды. При продолжении подача новых численных задач была запрещена проверкой.

Отчётность исправлена: полнота определяется проверенными стартами и парами; повреждённые расчётные части по-прежнему вызывают ошибку. Команда выводит итог и пути к артефактам.

По выбору пользователя 55 старых стартов dSGP4 и прежний пилот сохранены в архиве. Серия dSGP4 рассчитана актуальным алгоритмом. Длительные расчёты Orekit не повторялись.

Сохранено побайтно 58742 исходных файлов результатов и пилотов; изменений нет.

Архивы:

- `C:\Users\Gavriil\VS_projects\space_modeling\orekit_propagator\results\study\pilot\validation_100\archive\dsgp4_first_starts_before_equinoctial_fit_20261117T150057937056Z`: 204 файлов.
- `C:\Users\Gavriil\VS_projects\space_modeling\orekit_propagator\results\study\validation_100\dsgp4\archive\fit_lm_before_equinoctial_fit_20261117T150343774379Z`: 112 файлов.

Команды comparison/100 и report/10 завершились с кодом 0. Повтор comparison/100 выполнен с запретом подачи новых численных задач; код 0. Полный набор тестов: tests.xml. Проверки результатов: results_checks.json.

Итоговое покрытие, исключения и проверка начального состояния:

```json
{
  "reports": [
    {
      "sample": "10",
      "study": "ablation",
      "status": "complete",
      "matched_pairs": 11917,
      "coverage": [
        {
          "model": "full",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_drag",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_sun",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_moon",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_srp",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_earth_radiation",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_solid_tides",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_ocean_tides",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "no_relativity",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "exponential_atmosphere",
          "status": "complete",
          "completed_pairs": 11917,
          "successful_pairs": 11917,
          "excluded_pairs": 0,
          "pending_pairs": 0
        }
      ]
    },
    {
      "sample": "100",
      "study": "comparison",
      "status": "complete",
      "matched_pairs": 218074,
      "coverage": [
        {
          "model": "Orekit",
          "status": "complete",
          "completed_pairs": 218074,
          "successful_pairs": 218074,
          "excluded_pairs": 0,
          "pending_pairs": 0
        },
        {
          "model": "dSGP4",
          "status": "complete",
          "completed_pairs": 218074,
          "successful_pairs": 218074,
          "excluded_pairs": 0,
          "pending_pairs": 0
        }
      ]
    }
  ],
  "notebooks": [
    {
      "path": "C:\\Users\\Gavriil\\VS_projects\\space_modeling\\orekit_propagator\\notebooks\\validation_10\\ablation_ru.ipynb",
      "code_cells": 7,
      "errors": 0
    },
    {
      "path": "C:\\Users\\Gavriil\\VS_projects\\space_modeling\\orekit_propagator\\notebooks\\validation_10\\comparison_ru.ipynb",
      "code_cells": 7,
      "errors": 0
    },
    {
      "path": "C:\\Users\\Gavriil\\VS_projects\\space_modeling\\orekit_propagator\\notebooks\\validation_100\\comparison_ru.ipynb",
      "code_cells": 7,
      "errors": 0
    }
  ],
  "starts": 14118,
  "pairs": 218074,
  "statuses": {
    "ok": 218074
  },
  "independent_position_residual_max_m": 3.36974651034667e-05,
  "independent_velocity_residual_max_m_s": 1.2949819146349835e-08
}
```
