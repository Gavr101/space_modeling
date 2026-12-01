from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from orbit_propagators import (DataPaths,IntegratorSettings,Sgp4FitSettings,ablation_scenarios)
from orbit_propagators.data import build_plan,load_sample
from orbit_propagators.propagation import time_grid,validate_state
from orbit_propagators.analysis import residuals,summarize,matched_models,bin_indices,paired_effects
from orbit_propagators.runner import make_task,read_parts
from orbit_propagators.bstar import select_bstar
from orbit_propagators.gravity_ablation import gravity_scenarios


def test_verified_selection_counts_and_reachable_successors():
    for sample,counts in [('10',(1186,11917)),('100',(14118,218074))]:
        obs,starts,pairs,_=load_sample(DataPaths().vcm,sample)
        assert (len(starts),len(pairs))==counts
        assert (pairs.horizon_s.gt(0)&pairs.horizon_s.le(259200)).all()
        assert not pairs.pair_id.duplicated().any()
        assert pairs.groupby('start_id').horizon_s.apply(lambda x:np.all(np.diff(x)>0)).all()
        task=make_task('orekit',starts.start_id.iloc[0],obs,pairs.loc[pairs.start_id.eq(starts.start_id.iloc[0])],
            DataPaths(),ablation_scenarios()['full'],IntegratorSettings().__dict__,{},None)
        assert 'reference' not in str(task.keys())
        assert task['state'].shape==(6,)


def test_plan_does_not_bridge_missing_edge_or_shift_daily_anchor():
    epochs=pd.Timestamp('2023-01-01',tz='UTC')+pd.to_timedelta([0,10,23,25,30,48,72],unit='h')
    obs=pd.DataFrame(dict(observation_id=list('abcdefg'),segment_id='segment',norad_id=1,epoch_utc=epochs))
    edges=pd.DataFrame(dict(start_observation_id=list('abdef'),end_observation_id=list('bcefg')))
    starts,pairs=build_plan(obs,edges)
    assert starts.start_id.tolist()==list('adf')
    assert set(pairs.loc[pairs.start_id.eq('a'),'reference_observation_id'])==set('bc')
    assert 'd' not in pairs.loc[pairs.start_id.eq('a'),'reference_observation_id'].tolist()
    assert starts.day_index.tolist()==[0,1,2]
    assert 'g' in pairs.loc[pairs.start_id.eq('d'),'reference_observation_id'].tolist()


def test_time_grid_keeps_exact_epochs_and_rejects_bad_inputs():
    assert np.array_equal(time_grid(60.,output_times_seconds=np.array([1e-8,59.999999999])),[0.,1e-8,59.999999999,60.])
    assert np.array_equal(time_grid(0.),[0.])
    assert np.array_equal(time_grid(125.,60.),[0.,60.,120.,125.])
    for times in [[10,5],[1,1],[float('nan')],[-1],[61],[]]:
        with pytest.raises(ValueError):time_grid(60.,output_times_seconds=np.array(times))
    for duration in [float('nan'),float('inf'),-1.]:
        with pytest.raises(ValueError):time_grid(duration)
    with pytest.raises(ValueError):validate_state(np.ones((2,3)),0)


def test_ablation_is_one_change_and_thresholds_are_strict():
    scenarios=ablation_scenarios();full=scenarios['full']
    assert len(scenarios)==10
    for name,force in scenarios.items():
        assert sum(full.__dict__[k]!=v for k,v in force.__dict__.items())==(name!='full')
    expected={f'gravity_{n}x{n}':replace(full,gravity_degree=n,gravity_order=n)
              for n in (10,20,30,40,50)}
    assert gravity_scenarios()==expected
    assert Sgp4FitSettings(bstar=-1e-4).position_threshold_m==.001
    with pytest.raises(ValueError):IntegratorSettings(max_step_seconds=0)


def test_causal_bstar_rejects_future_and_conflicting_epoch():
    obs=pd.DataFrame(dict(observation_id=['start'],norad_id=[1],epoch_utc=pd.to_datetime(['2023-01-06'],utc=True)))
    history=pd.DataFrame(dict(norad_id=[1]*4,epoch=pd.to_datetime(['2023-01-01','2023-01-05','2023-01-05','2023-01-07'],utc=True),
        bstar=[0.,1e-4,2e-4,3e-4],record_id=['a','b','c','d'],source_file='archive',source_file_sha256='hash'))
    selected,rejected=select_bstar(obs,history)
    assert selected.bstar_per_earth_radius.iloc[0]==0.
    assert selected.bstar_age_seconds.iloc[0]==120*3600
    assert len(rejected)==1
    missing,_=select_bstar(obs,history,119)
    assert missing.bstar_status.iloc[0]=='input_unavailable'


def sample_frame() -> pd.DataFrame:
    ref=np.array([7e6,0,0,0,7500,0.]);pred=ref+np.array([3.,-4.,12.,.1,-.2,.3])
    row=dict(pair_id='p',start_id='s',norad_id=1,segment_id='g',initial_observation_id='s',reference_observation_id='r',
             horizon_s=900.,status='ok')
    for i in range(6):
        row.update({f'reference_{i}_si':ref[i],f'initial_{i}_si':ref[i],f'predicted_{i}_si':pred[i]})
    return pd.DataFrame([row])


def test_signed_rtn_speed_metrics_and_empty_bins():
    frame=residuals(sample_frame());r=frame.iloc[0]
    assert r.position_error_m==13.
    assert (r.radial_error_m,r.along_track_error_m,r.cross_track_error_m)==(3.,-4.,12.)
    assert (r.abs_radial_error_m,r.abs_along_track_error_m,r.abs_cross_track_error_m)==(3.,4.,12.)
    assert r.velocity_error_m_s==pytest.approx(np.sqrt(.14))
    assert r.speed_difference_m_s<0
    assert bin_indices(np.array([900.,1800.,259200.]),[0,.25,.5,72]).tolist()==[0,1,2]
    summary=summarize({'model':frame},[0,.25,.5,72])
    assert summary.loc[summary.bin_index.eq(1),'pairs'].eq(0).all()
    assert summary.loc[summary.bin_index.eq(1),'median'].isna().all()
    assert summary.loc[summary.metric.eq('along_track_error_m')&summary.bin_index.eq(0),'bias'].iloc[0]==-4.


def test_component_magnitudes_are_taken_before_quantiles():
    a=sample_frame();b=a.copy();b['pair_id']='p2'
    b['predicted_1_si']=b.reference_1_si+2.
    frame=residuals(pd.concat([a,b],ignore_index=True))
    summary=summarize({'model':frame},[0,1])
    signed=summary.loc[summary.bin_index.eq(-1)&summary.metric.eq('along_track_error_m')].iloc[0]
    absolute=summary.loc[summary.bin_index.eq(-1)&summary.metric.eq('abs_along_track_error_m')].iloc[0]
    assert signed['median']==-1.
    assert (absolute.p25,absolute['median'],absolute.p75)==(2.5,3.,3.5)
    assert absolute['median']!=abs(signed['median'])


def test_ablation_change_of_magnitude_keeps_sign_of_improvement():
    full=sample_frame();full['predicted_0_si']=full.reference_0_si-3.
    scenario=full.copy();scenario['predicted_0_si']=scenario.reference_0_si+1.
    result=paired_effects(full,scenario,'no_drag',None,[0,1]).iloc[0]
    assert result.change_radial_error_m==4.
    assert result.change_abs_radial_error_m==-2.


def test_ablation_visualizations_match_each_scenario_with_full(tmp_path):
    from orbit_propagators.altitude_analysis import ablation_comparisons

    source = sample_frame()
    another = source.assign(pair_id='another')
    full = pd.concat([source, another], ignore_index=True)
    root = tmp_path / 'validation_10' / 'orekit'
    for name, frame in [('full', full), ('no_drag', source), ('no_srp', another)]:
        output = root / name
        output.mkdir(parents=True)
        frame.to_parquet(output / 'predictions.parquet')
    pd.DataFrame(dict(observation_id=['s', 'r'], segment_id='g', norad_id=1,
        epoch_utc=pd.date_range('2025-01-01', periods=2, freq='15min', tz='UTC'),
        position_x_km=[7000., 7300.], position_y_km=0., position_z_km=0.,
    )).to_parquet(tmp_path / 'validation_10_observations.parquet')
    results = list(ablation_comparisons(tmp_path, tmp_path, tmp_path, '10',
                                      ['no_drag', 'no_srp', 'no_sun'],
                                      'arc_mean', ('radial_error_m',)))
    assert [(name, pairs.index.tolist()) for name, pairs, _, _ in results] == [
        ('no_drag', ['p']), ('no_srp', ['another'])]
    for name, pairs, models, partial in results:
        assert partial and models['full'].index.equals(models[name].index)
        assert models['full'].index.equals(pairs.index)


def test_matching_rejects_different_reference_and_excludes_failures():
    a=sample_frame();b=a.copy();b.loc[0,'reference_0_si']+=1
    with pytest.raises(ValueError):matched_models({'a':a,'b':b})
    b=a.copy();b['status']='fit_failed'
    matched,ids=matched_models({'a':a,'b':b})
    assert ids==[] and all(x.empty for x in matched.values())


def test_resolution_marks_norm_and_signed_components_independently():
    full=sample_frame();scenario=full.copy();scenario.loc[0,'predicted_0_si']+=2.
    sensitivity=pd.DataFrame(dict(sample=['10','10'],scenario=['full','no_drag'],horizon_s=[900.,900.],
        position_sensitivity_m=[.5,.5],velocity_sensitivity_m_s=[.001,.001]))
    effect=paired_effects(full,scenario,'no_drag',sensitivity,[0,.25,.5,72]).iloc[0]
    assert effect['change_position_error_m']==pytest.approx(np.sqrt(185)-13)
    assert effect['change_radial_error_m']==2.
    assert bool(effect['numerically_unresolved_position_error_m'])
    assert not bool(effect['numerically_unresolved_radial_error_m'])
