"""Baseline-пропагатор на Orekit через `orekit-jpype`.

Класс имеет тот же внешний формат, что и `Spacecraft`: вход и выход - массивы
SI в инерциальной системе GCRF. Данные Orekit берутся из локального cache
`data/cache`, где лежат официальный `orekit-data` и EGM2008 `.gfc`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .constants import MU_EARTH, R_EARTH
from .forces import ForceSettings, SpacecraftParameters
from .propagation import normalize_output_times, output_times


WGS84_FLATTENING = 1.0 / 298.257223563
KNOCKE_ANGULAR_RESOLUTION_RAD = float(np.deg2rad(15.0))
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OREKIT_DATA_PATH = PROJECT_ROOT / "data" / "cache" / "orekit-data-unpacked" / "orekit-data-main"
DEFAULT_EGM2008_FILE = PROJECT_ROOT / "data" / "cache" / "egm2008.gfc"
DEFAULT_OREKIT_GRAVITY_CACHE = PROJECT_ROOT / "data" / "cache" / "orekit-gravity"
_CONFIGURED_DATA_PATHS: set[str] = set()


def _ensure_orekit_vm() -> None:
    """Запустить JVM, используя JDK из `.venv` через jdk4py, если системный Java не настроен."""
    import jpype

    if jpype.isJVMStarted():
        return
    try:
        import jdk4py

        os.environ.setdefault("JAVA_HOME", str(jdk4py.JAVA_HOME))
    except Exception:
        pass

    import orekit_jpype as orekit

    # Explicit bundled JVM path prevents JAVA_HOME/system Java from silently
    # changing the runtime of reproducible Orekit experiments.
    import jdk4py
    vm_library = Path(jdk4py.JAVA_HOME) / ("bin/server/jvm.dll" if os.name == "nt" else "lib/server/libjvm.so")
    orekit.initVM(jvmpath=str(vm_library))


def _absolute_date_from_unix(epoch_seconds: float):
    """Преобразовать POSIX timestamp в календарную эпоху UTC Orekit.

    Нельзя просто сдвигать J2000 на разность UNIX-секунд: `shiftedBy` считает
    физические SI-секунды, а POSIX timestamp не включает високосные секунды.
    Прямое создание UTC-даты сохраняет ту же календарную эпоху, что и Astropy.
    """
    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    utc_datetime = datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc)
    seconds = utc_datetime.second + utc_datetime.microsecond / 1_000_000.0
    return AbsoluteDate(
        utc_datetime.year,
        utc_datetime.month,
        utc_datetime.day,
        utc_datetime.hour,
        utc_datetime.minute,
        seconds,
        TimeScalesFactory.getUTC(),
    )


def _truncated_egm2008_file(source_file: str | Path, degree: int, order: int) -> Path | None:
    """Создать маленький `.gfc` только с нужными степенью/порядком для Orekit.

    Полный EGM2008 занимает сотни мегабайт. Orekit при первом чтении gravity
    field сканирует файл, поэтому для интерактивных расчётов дешевле держать
    воспроизводимый срез коэффициентов под выбранные `degree/order`.
    """
    source = Path(source_file)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    if not source.exists():
        return None

    DEFAULT_OREKIT_GRAVITY_CACHE.mkdir(parents=True, exist_ok=True)
    target = DEFAULT_OREKIT_GRAVITY_CACHE / f"egm2008_{int(degree)}x{int(order)}.gfc"
    if target.exists() and target.stat().st_mtime >= source.stat().st_mtime:
        return target

    with source.open("r", encoding="utf-8", errors="ignore") as src, target.open("w", encoding="utf-8") as dst:
        in_header = True
        for line in src:
            parts = line.split()
            if in_header:
                dst.write(line)
                if parts and parts[0].lower() == "end_of_head":
                    in_header = False
                continue
            if not parts or parts[0].lower() != "gfc" or len(parts) < 7:
                continue
            n = int(parts[1])
            m = int(parts[2])
            if n <= degree and m <= min(n, order):
                dst.write(line)
            if n > degree:
                break
    return target


@dataclass(slots=True)
class OrekitSpacecraft:
    """Orekit baseline с интерфейсом, совместимым с `Spacecraft`.

    Используемые силы подключаются через штатные модели Orekit. Если конкретная
    модель не может быть создана из-за отсутствующих данных или отличий версии
    Orekit, класс сохраняет причину в `capability_warnings` и продолжает расчёт
    с оставшимися силами.
    """

    parameters: SpacecraftParameters = field(default_factory=SpacecraftParameters)
    forces: ForceSettings = field(default_factory=ForceSettings)
    gravity_coefficients_file: str | Path = DEFAULT_EGM2008_FILE
    space_weather_file: str | Path | None = PROJECT_ROOT / "data" / "cache" / "SW-All.csv"
    orekit_data_path: str | Path | None = DEFAULT_OREKIT_DATA_PATH
    min_step_seconds: float = 1.0
    max_step_seconds: float = 300.0
    position_tolerance_m: float = 1.0
    inertial_frame: str = "GCRF"
    vcm_space_weather: tuple[float, float, float] | None = None
    capability_warnings: list[str] = field(default_factory=list)
    active_force_models: list[str] = field(default_factory=list)
    _space_weather_proxy: object | None = field(default=None, init=False, repr=False)

    def _configure_data(self) -> bool:
        """Подключить локальные данные Orekit и вернуть признак успеха."""
        if self.orekit_data_path is None:
            self.capability_warnings.append("Orekit data path is disabled; only force models not requiring data can work.")
            return False
        from java.io import File
        from org.orekit.data import DataContext, DirectoryCrawler

        manager = DataContext.getDefault().getDataProvidersManager()
        configured_any = False

        gravity_file = _truncated_egm2008_file(
            self.gravity_coefficients_file,
            self.forces.gravity_degree,
            self.forces.gravity_order,
        )
        if gravity_file is not None:
            gravity_dir = gravity_file.parent.resolve()
            resolved = str(gravity_dir)
            if resolved not in _CONFIGURED_DATA_PATHS:
                manager.addProvider(DirectoryCrawler(File(str(gravity_dir))))
                _CONFIGURED_DATA_PATHS.add(resolved)
            configured_any = True
        else:
            self.capability_warnings.append(f"EGM2008 source file does not exist: {self.gravity_coefficients_file}")

        data_path = Path(self.orekit_data_path)
        if not data_path.is_absolute():
            data_path = PROJECT_ROOT / data_path
        if not data_path.exists():
            self.capability_warnings.append(f"Orekit data path does not exist: {data_path}")
            return configured_any
        resolved = str(data_path.resolve())
        if resolved not in _CONFIGURED_DATA_PATHS:
            manager.addProvider(DirectoryCrawler(File(str(data_path))))
            _CONFIGURED_DATA_PATHS.add(resolved)
        return True

    def _add_central_gravity(self, propagator) -> None:
        """Добавить центральную гравитацию как аварийный минимум."""
        from org.orekit.forces.gravity import NewtonianAttraction

        propagator.addForceModel(NewtonianAttraction(MU_EARTH))

    def _add_force_models(self, propagator, body_frame, earth_shape) -> None:
        """Добавить выбранные модели сил Orekit."""
        from jpype import JArray, JDouble, JProxy
        from org.orekit.bodies import CelestialBodyFactory
        from org.orekit.forces.drag import DragForce, IsotropicDrag
        from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel, OceanTides, Relativity, SolidTides, ThirdBodyAttraction
        from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
        from org.orekit.forces.radiation import (
            IsotropicRadiationSingleCoefficient,
            KnockeRediffusedForceModel,
            SolarRadiationPressure,
        )
        from org.orekit.models.earth.atmosphere import NRLMSISE00, NRLMSISE00InputParameters, SimpleExponentialAtmosphere
        from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
        from org.orekit.time import AbsoluteDate
        from org.orekit.time import TimeScalesFactory
        from org.orekit.utils import IERSConventions

        self.capability_warnings.clear()
        provider = None
        try:
            provider = GravityFieldFactory.getNormalizedProvider(
                int(self.forces.gravity_degree),
                int(self.forces.gravity_order),
            )
            propagator.addForceModel(HolmesFeatherstoneAttractionModel(body_frame, provider))
        except Exception as exc:
            self._add_central_gravity(propagator)
            self.capability_warnings.append(f"EGM2008 gravity was not enabled in Orekit: {exc}")

        try:
            sun = CelestialBodyFactory.getSun()
            moon = CelestialBodyFactory.getMoon()
        except Exception as exc:
            sun = None
            moon = None
            self.capability_warnings.append(f"Sun/Moon ephemerides were not loaded in Orekit: {exc}")

        if self.forces.third_body_sun and sun is not None:
            try:
                propagator.addForceModel(ThirdBodyAttraction(sun))
            except Exception as exc:
                self.capability_warnings.append(f"Sun third-body force was not enabled in Orekit: {exc}")
        if self.forces.third_body_moon and moon is not None:
            try:
                propagator.addForceModel(ThirdBodyAttraction(moon))
            except Exception as exc:
                self.capability_warnings.append(f"Moon third-body force was not enabled in Orekit: {exc}")

        if self.forces.density_model is not None:
            try:
                if self.forces.density_model == "nrlmsise00":
                    if sun is None:
                        raise RuntimeError("Sun ephemerides are required for NRLMSISE-00.")
                    if self.vcm_space_weather is None:
                        space_weather = CssiSpaceWeatherData("SpaceWeather-All-v1.2.txt")
                    else:
                        f10, average_f10, average_ap = self.vcm_space_weather
                        if not (np.isfinite(f10) and f10 > 0 and np.isfinite(average_f10) and average_f10 > 0
                                and np.isfinite(average_ap) and 0 <= average_ap <= 400):
                            raise ValueError("VCM F10/F10A must be positive; Ap must be finite in [0,400].")
                        self._space_weather_proxy = JProxy(NRLMSISE00InputParameters, dict={
                            "getMinDate": lambda: AbsoluteDate.PAST_INFINITY,
                            "getMaxDate": lambda: AbsoluteDate.FUTURE_INFINITY,
                            "getDailyFlux": lambda date: float(f10),
                            "getAverageFlux": lambda date: float(average_f10),
                            "getAp": lambda date: JArray(JDouble)([float(average_ap), 0., 0., 0., 0., 0., 0.]),
                        })
                        space_weather = self._space_weather_proxy
                    atmosphere = NRLMSISE00(space_weather, sun, earth_shape)
                    if self.vcm_space_weather is not None:
                        # Switch 9=1 uses daily Ap (element 0); -1 would require
                        # a measured three-hour history, absent from VCM.
                        atmosphere = atmosphere.withSwitch(9, 1)
                else:
                    atmosphere = SimpleExponentialAtmosphere(earth_shape, 1.225, 0.0, 8500.0)
                drag = IsotropicDrag(
                    float(self.parameters.area_m2),
                    float(self.parameters.drag_coefficient),
                )
                propagator.addForceModel(DragForce(atmosphere, drag))
            except Exception as exc:
                self.capability_warnings.append(f"Drag was not enabled in Orekit: {exc}")

        radiation = IsotropicRadiationSingleCoefficient(
            float(self.parameters.area_m2),
            float(self.parameters.reflectivity_coefficient),
        )
        if self.forces.solar_radiation_pressure:
            try:
                if sun is None:
                    raise RuntimeError("Sun ephemerides are required for SRP.")
                propagator.addForceModel(SolarRadiationPressure(sun, earth_shape, radiation))
            except Exception as exc:
                self.capability_warnings.append(f"SRP was not enabled in Orekit: {exc}")

        if self.forces.earth_radiation_model:
            try:
                if sun is None:
                    raise RuntimeError("Sun ephemerides are required for the Knocke rediffused model.")
                propagator.addForceModel(
                    KnockeRediffusedForceModel(sun, radiation, float(R_EARTH), KNOCKE_ANGULAR_RESOLUTION_RAD)
                )
            except Exception as exc:
                self.capability_warnings.append(f"Earth radiation was not enabled in Orekit: {exc}")

        if self.forces.tide_model:
            try:
                if provider is None or sun is None or moon is None:
                    raise RuntimeError("Gravity field and Sun/Moon ephemerides are required for solid tides.")
                ut1 = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)
                tide_system = provider.getTideSystem() if hasattr(provider, "getTideSystem") else TideSystem.ZERO_TIDE
                bodies = JArray(type(sun))([sun, moon])
                propagator.addForceModel(
                    SolidTides(
                        body_frame,
                        float(R_EARTH),
                        float(MU_EARTH),
                        tide_system,
                        IERSConventions.IERS_2010,
                        ut1,
                        bodies,
                    )
                )
            except Exception as exc:
                self.capability_warnings.append(f"Solid tides were not enabled in Orekit: {exc}")

        if self.forces.ocean_tides:
            try:
                ut1 = TimeScalesFactory.getUT1(IERSConventions.IERS_2010, True)
                propagator.addForceModel(
                    OceanTides(
                        body_frame,
                        float(R_EARTH),
                        float(MU_EARTH),
                        6,
                        6,
                        IERSConventions.IERS_2010,
                        ut1,
                    )
                )
            except Exception as exc:
                self.capability_warnings.append(f"Ocean tides were not enabled in Orekit: {exc}")

        if self.forces.relativity:
            try:
                propagator.addForceModel(Relativity(float(MU_EARTH)))
            except Exception as exc:
                self.capability_warnings.append(f"Relativity was not enabled in Orekit: {exc}")

    def propagate(
        self,
        initial_state: np.ndarray,
        *,
        epoch_seconds: float,
        duration_seconds: float,
        step_seconds: float = 60.0,
        output_times_seconds: np.ndarray | None = None,
        with_transition: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Распространить орбиту Orekit baseline и вернуть времена [с] и состояния SI."""
        _ensure_orekit_vm()
        self.capability_warnings.clear()
        self._configure_data()

        from org.hipparchus.geometry.euclidean.threed import Vector3D
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.frames import FramesFactory
        from org.orekit.orbits import CartesianOrbit
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.numerical import NumericalPropagator
        from org.orekit.utils import PVCoordinates
        from org.orekit.bodies import OneAxisEllipsoid
        from org.orekit.utils import IERSConventions

        state0 = np.asarray(initial_state, dtype=float).reshape(6)
        times = (
            normalize_output_times(output_times_seconds, float(duration_seconds))
            if output_times_seconds is not None
            else output_times(float(duration_seconds), float(step_seconds))
        )

        if self.inertial_frame == "EME2000":
            frame = FramesFactory.getEME2000()
        elif self.inertial_frame == "GCRF":
            frame = FramesFactory.getGCRF()
        else:
            raise ValueError(f"Unsupported Orekit inertial frame: {self.inertial_frame}")
        body_frame = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
        earth_shape = OneAxisEllipsoid(float(R_EARTH), float(WGS84_FLATTENING), body_frame)
        date0 = _absolute_date_from_unix(epoch_seconds)
        pv0 = PVCoordinates(
            Vector3D(float(state0[0]), float(state0[1]), float(state0[2])),
            Vector3D(float(state0[3]), float(state0[4]), float(state0[5])),
        )
        orbit0 = CartesianOrbit(pv0, frame, date0, MU_EARTH)

        tolerance = NumericalPropagator.tolerances(float(self.position_tolerance_m), orbit0, orbit0.getType())
        integrator = DormandPrince853Integrator(
            float(self.min_step_seconds),
            float(self.max_step_seconds),
            tolerance[0],
            tolerance[1],
        )
        propagator = NumericalPropagator(integrator)
        propagator.setInitialState(SpacecraftState(orbit0, float(self.parameters.mass_kg)))
        propagator.setOrbitType(orbit0.getType())
        self._add_force_models(propagator, body_frame, earth_shape)
        self.active_force_models = [str(model.getClass().getSimpleName()) for model in propagator.getAllForceModels()]

        if with_transition:
            if len(times) != 2 or not np.isclose(times[0], 0.0):
                raise ValueError("Transition output requires times [0, duration].")
            harvester = propagator.setupMatricesComputation("vcm_stm", None, None)
            final_state = propagator.propagate(date0.shiftedBy(float(times[-1])))
            pv = final_state.getPVCoordinates(frame)
            position = pv.getPosition()
            velocity = pv.getVelocity()
            states = np.array([
                state0,
                [position.getX(), position.getY(), position.getZ(),
                 velocity.getX(), velocity.getY(), velocity.getZ()],
            ], dtype=float)
            transition = np.asarray(harvester.getStateTransitionMatrix(final_state).getData(), dtype=float)
            if transition.shape != (6, 6) or not np.all(np.isfinite(transition)):
                raise RuntimeError("Orekit returned an invalid 6x6 state transition matrix.")
            return times, states, transition

        generator = propagator.getEphemerisGenerator()
        final_date = date0.shiftedBy(float(times[-1]))
        propagator.propagate(final_date)
        ephemeris = generator.getGeneratedEphemeris()

        states = np.zeros((len(times), 6), dtype=float)
        for idx, t_seconds in enumerate(times):
            propagated = ephemeris.propagate(date0.shiftedBy(float(t_seconds)))
            pv = propagated.getPVCoordinates(frame)
            position = pv.getPosition()
            velocity = pv.getVelocity()
            states[idx] = [
                position.getX(),
                position.getY(),
                position.getZ(),
                velocity.getX(),
                velocity.getY(),
                velocity.getZ(),
            ]
        return times, states
