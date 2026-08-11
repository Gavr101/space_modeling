# Open-source baseline для `propagator`

Поиск выполнен 10 августа 2026 года через Open Literature в режимах `balanced`,
`recent` и точечными запросами по названиям пакетов. Semantic Scholar отвечал
`429 Too Many Requests`, поэтому итоговая выборка опирается на Crossref, arXiv и
официальную документацию проектов. Число цитирований ниже взято из Crossref и
является лишь индикатором распространённости: программное обеспечение часто
используют без цитирования основной статьи.

## Рекомендуемый набор

| Приоритет | Проект | Почему полезен | Публикация и метрика |
|---:|---|---|---|
| 1 | GMAT | зрелый независимый baseline NASA для LEO, lunar и deep-space; есть propagation, optimization и navigation | validation paper 2014, 38 цитирований Crossref |
| 2 | Tudat/TudatPy | наиболее удобный второй high-fidelity Python baseline; численная пропагация, оценивание параметров и широкий набор сил | EPSC 2022, 7 цитирований Crossref; свежая SSA/preprint работа 2025 |
| 3 | SSAPy | самый близкий к задаче проект: Earth-orbit SSA от LEO до cislunar, настраиваемые силы, наблюдения и uncertainty | JOSS 2025, пока 0 цитирований Crossref из-за новизны |
| 4 | Basilisk | полезен для проверки связанных орбитальной и угловой динамик, attitude-dependent drag/SRP и GNC | journal paper 2020, 66 цитирований Crossref |

### GMAT

GMAT поддерживается NASA и имеет актуальный open-source релиз R2026. В типовом
LEO-сценарии доступны сферические гармоники Земли, атмосфера, SRP и третьи тела.
Это сильный независимый эталон, потому что его реализация и набор данных не
связаны с Java/Orekit или Python-кодом `propagator`.

- NASA Software Catalog: https://software.nasa.gov/software/GSC-19640-1
- Verification and Validation: https://doi.org/10.2514/6.2014-4151
- Документация force model: https://documentation.help/gmat/ForceModel.html

Главный минус для автоматизированного теста - более тяжёлая интеграция: удобнее
генерировать GMAT script, запускать процесс и читать CSV-эфемериды, чем вызывать
модель на каждом шаге оптимизатора.

### Tudat/TudatPy

Tudat позволяет отдельно сохранять вклады ускорений, что особенно удобно для
нашего force-by-force аудита. Доступны сферические гармоники, third-body,
аэродинамика, radiation pressure, relativity, эмпирические ускорения и
одновременная пропагация нескольких состояний.

- Обзор TudatPy: https://doi.org/10.5194/epsc2022-253
- Свежая работа по high-fidelity estimation и SSA: https://arxiv.org/abs/2510.23179
- Официальный список ускорений: https://docs.tudat.space/en/stable/user-guide/state-propagation/propagation-setup/translational/available-acceleration-models.html

Это лучший следующий baseline после Orekit: интерфейс Python упрощает запуск
одинаковой сетки эпох и выгрузку отдельных ускорений.

### SSAPy

SSAPy создан именно для Space Situational Awareness. Публикация заявляет
настраиваемую force propagation с моделями Земли, Луны, атмосферы, излучения и
манёвров, наблюдения в нескольких системах координат и uncertainty
quantification. Реализация в основном векторизована и допускает параллельный
расчёт множества объектов.

- JOSS paper: https://doi.org/10.21105/joss.08147
- Open-access PDF: https://joss.theoj.org/papers/10.21105/joss.08147.pdf

Проект новый, поэтому он слабее как исторически проверенный эталон, но очень
интересен для пакетных сравнений большого каталога LEO-объектов.

### Basilisk

Basilisk моделирует не только орбиту, но и attitude, environment и flight
software. Он особенно полезен, когда cannonball-приближение станет главным
источником ошибки и потребуется учитывать ориентацию площади, панели или
аэродинамические моменты.

- Framework paper: https://doi.org/10.2514/1.I010762
- Официальная документация: https://www.hanspeterschaub.info/bskMain.html

Для текущего сравнения одной поступательной траектории Basilisk тяжелее Tudat и
SSAPy, поэтому его разумно подключать четвёртым.

## Не включён в основной набор

`poliastro` имеет простой Python API и публикацию 2022 года с 5 цитированиями
Crossref (https://doi.org/10.25080/majora-212e5952-015), но официальный
репозиторий архивирован. Он остаётся полезным для учебных и двухтельных задач,
однако не подходит как развивающийся high-fidelity baseline.

## Единый протокол сравнения

Для всех baseline следует использовать один и тот же протокол:

1. Одна UTC-эпоха, GCRS/GCRF, SI и одинаковое начальное состояние.
2. Одна сетка выходных эпох, не внутренний шаг интегратора.
3. Последовательное включение сил: central, EGM, third-body, drag, SRP, tides.
4. Сначала сравнение мгновенных ускорений, затем дуг 10 минут, 1 час и 12 часов.
5. Невязки `dr` в RTN и норма `dv`, плюс время расчёта и число вычислений RHS.
6. Отдельная фиксация файлов gravity, EOP, space weather и эфемерид.

Практический следующий шаг - адаптер TudatPy с тем же методом `propagate`, после
него SSAPy. GMAT лучше добавить как внешний пакетный regression baseline, а
Basilisk оставить для эксперимента с ориентацией аппарата.
