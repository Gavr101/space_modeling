"""Интеграционные проверки реальной JVM, прежнего Orekit и независимого SGP4."""
from dataclasses import asdict
from pathlib import Path
import sys
import json
import numpy as np
import pytest
from orbit_propagators import *
from orbit_propagators.data import load_sample,STATE_COLUMNS
from orbit_propagators.runtime import configure_data,absolute_date,transform_state
from orbit_propagators.runner import run_model,read_parts


@pytest.fixture(scope='module')
def sample():
    return load_sample(DataPaths().vcm,'10')


def test_utc_leap_second_and_frame_roundtrip(sample):
    configure_data(DataPaths())
    assert absolute_date(1483228800.).durationFrom(absolute_date(1483228799.))==2.
    obs,starts,_,_=sample;r=obs.loc[starts.start_id.iloc[0]]
    state=r[list(STATE_COLUMNS)].to_numpy(float)*1000;date=absolute_date(r.epoch_utc.timestamp())
    teme=transform_state(state,date,'EME2000','TEME')
    restored=transform_state(teme,date,'TEME','EME2000')
    # Two PV rotations in float64: bound by 64 eps times the vector norm.
    np.testing.assert_allclose(restored[:3],state[:3],rtol=0,atol=64*np.finfo(float).eps*np.linalg.norm(state[:3]))
    np.testing.assert_allclose(restored[3:],state[3:],rtol=0,atol=64*np.finfo(float).eps*np.linalg.norm(state[3:]))


def test_real_forces_initial_state_and_legacy_parity(sample):
    obs,starts,_,_=sample;r=obs.loc[starts.start_id.iloc[0]]
    state=r[list(STATE_COLUMNS)].to_numpy(float)*1000
    physical=SpacecraftParameters(drag_coefficient=r.ballistic_coefficient_m2_kg,reflectivity_coefficient=r.srp_coefficient_m2_kg)
    weather=SpaceWeather(r.f10,r.average_f10,r.average_ap)
    spacecraft=OrekitSpacecraft(parameters=physical,space_weather=weather)
    times,new=spacecraft.propagate(state,epoch_seconds=r.epoch_utc.timestamp(),duration_seconds=3600.,output_times_seconds=np.array([0.,123.456,3600.]))
    assert new.shape==(3,6) and np.array_equal(new[0],state)
    assert spacecraft.diagnostics['third_bodies']==['Moon','Sun']
    _, timed = spacecraft.propagate(state, epoch_seconds=r.epoch_utc.timestamp(), duration_seconds=3600.,
                                   output_times_seconds=times, record_segment_timing=True)
    np.testing.assert_array_equal(new, timed)
    segments = spacecraft.diagnostics['segment_timings']
    assert [(s['start_horizon_s'], s['end_horizon_s']) for s in segments] == [(0., 123.456), (123.456, 3600.)]
    assert all(s['integration_elapsed_seconds'] > 0 and s['sampling_elapsed_seconds'] > 0 for s in segments)
    assert sum(s['integration_elapsed_seconds'] for s in segments) == pytest.approx(
        segments[-1]['cumulative_integration_seconds'])
    zero=spacecraft.propagate(state,epoch_seconds=r.epoch_utc.timestamp(),duration_seconds=0.)[1]
    assert np.array_equal(zero,state[None,:])
    # This validation-only import is not a runtime dependency of the new package.
    if not (Path(__file__).resolve().parents[2]/'propagator/orekit_baseline.py').exists():
        pytest.skip('Legacy comparison source is unavailable in this standalone checkout')
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    Legacy=pytest.importorskip('propagator.orekit_baseline',exc_type=ImportError).OrekitSpacecraft
    from propagator.forces import ForceSettings as LegacyForces,SpacecraftParameters as LegacyParameters
    old_sc=Legacy(parameters=LegacyParameters(**asdict(physical)),forces=LegacyForces(**asdict(spacecraft.forces)),
        min_step_seconds=.001,max_step_seconds=30.,position_tolerance_m=1e-8,
        inertial_frame='EME2000',vcm_space_weather=(weather.f10,weather.average_f10,weather.average_ap))
    _,old=old_sc.propagate(state,epoch_seconds=r.epoch_utc.timestamp(),duration_seconds=3600.,output_times_seconds=times)
    assert not old_sc.capability_warnings
    np.testing.assert_allclose(new[:,:3],old[:,:3],rtol=0,atol=.001)
    np.testing.assert_allclose(new[:,3:],old[:,3:],rtol=0,atol=1e-6)


def test_force_analysis_matches_full_orekit_with_each_vcm_coefficients(sample):
    from orbit_propagators.force_analysis import _ForceModels, _MODEL_SCENARIOS, initial_force_accelerations
    from orbit_propagators.runtime import get_frame
    from orbit_propagators.settings import MU_EARTH, R_EARTH

    paths = DataPaths()
    obs, starts, _, _ = sample
    selected = starts.iloc[[0, 4, 456, 890, 1150]]
    table = initial_force_accelerations(paths, selected, '10', scenarios=('full',))
    model_keys = {**_MODEL_SCENARIOS, 'NewtonianAttraction': 'central_gravity',
                  'HolmesFeatherstoneAttractionModel': 'full'}
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.forces.gravity import NewtonianAttraction
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit
    from org.orekit.propagation import SpacecraftState
    from org.orekit.utils import IERSConventions, PVCoordinates

    frame = get_frame('EME2000')
    body = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(R_EARTH, 1/298.257223563, body)
    for oid, row in obs.loc[selected.start_id].iterrows():
        pv = row[list(STATE_COLUMNS)].to_numpy(float) * 1000
        date = absolute_date(row.epoch_utc.timestamp())
        orbit = CartesianOrbit(PVCoordinates(Vector3D(*pv[:3]), Vector3D(*pv[3:])), frame, date, MU_EARTH)
        state = SpacecraftState(orbit, 1.)
        baseline = OrekitSpacecraft(
            paths=paths,
            parameters=SpacecraftParameters(drag_coefficient=row.ballistic_coefficient_m2_kg,
                                            reflectivity_coefficient=row.srp_coefficient_m2_kg),
            space_weather=SpaceWeather(row.f10, row.average_f10, row.average_ap))
        built = _ForceModels([NewtonianAttraction(MU_EARTH)])
        baseline._add_force_models(built, body, earth)
        baseline._verify_forces(built)
        for model in built:
            label = str(model.getClass().getSimpleName())
            key = model_keys[str(model.getBodyName()) if label == 'ThirdBodyAttraction' else label]
            expected = model.acceleration(state, model.getParameters(date)).getNorm()
            np.testing.assert_allclose(table.loc[oid, key], expected, rtol=1e-12, atol=0)


def test_dsgp4_against_independent_sgp4_same_unrounded_elements(sample):
    from sgp4.api import Satrec,WGS84
    obs,starts,_,_=sample;r=obs.loc[starts.start_id.iloc[0]]
    state=r[list(STATE_COLUMNS)].to_numpy(float)*1000;epoch=r.epoch_utc.timestamp()
    sc=Sgp4Spacecraft(Sgp4FitSettings(bstar=7.4876e-5,norad_id=int(r.norad_id)))
    times,states=sc.propagate(state,epoch_seconds=epoch,duration_seconds=7200.,step_seconds=3600.)
    assert np.linalg.norm(states[0,:3]-state[:3])<=.001
    assert np.linalg.norm(states[0,3:]-state[3:])<=1e-6
    from orbit_propagators._lm import MeanElements
    d=sc.diagnostics;e,argp,inc,m,n,node=d['elements'];sat=Satrec()
    record=MeanElements.from_dict(d['full_precision_tle'])
    sat.sgp4init(WGS84,'i',int(r.norad_id),record.sgp4_epoch,sc.fit.bstar,d['ndot'],d['nddot'],e,argp,inc,m,n,node)
    # Independent UTC conversion: never reproduce the former MJD helper bug.
    from datetime import datetime,timezone
    from sgp4.api import jday
    dt=datetime.fromtimestamp(epoch,timezone.utc)
    jd,fr=jday(dt.year,dt.month,dt.day,dt.hour,dt.minute,dt.second+dt.microsecond/1e6)
    offset=((jd-record.epoch_jd_day)+(fr-record.epoch_jd_fraction))*1440.
    for t,actual in zip(times,states):
        error,rteme,vteme=sat.sgp4_tsince(offset+t/60.)
        assert error==0
        expected=transform_state(np.r_[rteme,vteme]*1000.,absolute_date(epoch).shiftedBy(float(t)),'TEME','EME2000')
        np.testing.assert_allclose(actual[:3],expected[:3],rtol=0,atol=.001)
        np.testing.assert_allclose(actual[3:],expected[3:],rtol=0,atol=1e-6)


def test_resume_exact_parts_and_hash_protection(sample,tmp_path):
    obs,starts,pairs,m=sample
    starts=starts.iloc[:1];pairs=pairs.loc[pairs.start_id.isin(starts.start_id)].iloc[:1]
    kwargs=dict(model='orekit',scenario='full',sample='10',obs=obs,starts=starts,pairs=pairs,paths=DataPaths(),
        forces=ForceSettings(),integrator=asdict(IntegratorSettings()),fit_settings={},bstar=None,
        input_provenance={'test':'one real start'},output=tmp_path/'resume',workers=1)
    output=run_model(**kwargs);first,meta=read_parts(output)
    segment, = meta[0]['diagnostics']['segment_timings']
    assert segment['end_horizon_s'] == pairs.horizon_s.iloc[0]
    assert 0 < segment['cumulative_integration_seconds'] < meta[0]['elapsed_seconds']
    original=(output/'parts'/f'{starts.start_id.iloc[0]}.parquet').read_bytes()
    run_model(**kwargs);second,_=read_parts(output)
    assert first.equals(second)
    assert original==(output/'parts'/f'{starts.start_id.iloc[0]}.parquet').read_bytes()
    with pytest.raises(RuntimeError,match='Incompatible'):
        run_model(**{**kwargs,'integrator':{**kwargs['integrator'],'max_step_seconds':15.}})
    part=output/'parts'/f'{starts.start_id.iloc[0]}.parquet'
    part.write_bytes(part.read_bytes()+b'corrupt')
    with pytest.raises(ValueError,match='corruption'):read_parts(output)
