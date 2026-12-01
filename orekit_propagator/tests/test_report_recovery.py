"""Coverage comes from committed results, independently of status.json."""
import json
from pathlib import Path

import pandas as pd
import pytest

from orbit_propagators.provenance import atomic_json, file_sha256, fingerprint
from test_protocol import sample_frame


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    import orbit_propagators.analysis as analysis
    monkeypatch.setattr(analysis, 'plot_distributions', lambda *args, **kwargs: [])
    config=json.loads((Path(__file__).resolve().parents[1]/'experiment.json').read_text('utf-8'))
    config['ablation']['scenarios']=['full']
    first=sample_frame()
    second=first.assign(start_id='s2',pair_id='p2',reference_observation_id='r2')
    frames=[first,second]
    plan=pd.concat(frames,ignore_index=True)
    target=tmp_path/'plans/validation_10'
    target.mkdir(parents=True)
    plan.to_parquet(target/'pairs.parquet',index=False)
    output=tmp_path/'validation_10/orekit/full'
    (output/'parts').mkdir(parents=True)
    configuration=dict(frame='EME2000',units={'position':'m','velocity':'m/s',
        'relative_time':'s','epoch':'UTC POSIX'},start_ids=['s','s2'],pair_ids=['p','p2'])
    digest=fingerprint(configuration)
    atomic_json(output/'manifest.json',dict(fingerprint=digest,configuration=configuration))
    def commit(frame):
        key=frame.start_id.iloc[0]
        data=output/'parts'/f'{key}.parquet'
        frame.to_parquet(data,index=False)
        atomic_json(data.with_suffix('.json'),dict(start_id=key,fingerprint=digest,
                    parquet_sha256=file_sha256(data),status='ok'))
    def report():
        analysis.build_reports(config,tmp_path,sample='10',studies=('ablation',))
        folder=tmp_path/'reports/validation_10/ablation'
        return (json.loads((folder/'analysis_manifest.json').read_text('utf-8')),
                pd.read_csv(folder/'coverage.csv').iloc[0])
    return output,frames,commit,report


@pytest.mark.parametrize('status', ['failed','running','partial',None,'invalid_json','invalid_utf8'])
def test_complete_parts_override_stale_missing_or_corrupt_status(checkpoint,status):
    output,frames,commit,report=checkpoint
    for frame in frames:
        commit(frame)
    if status=='invalid_json':
        (output/'status.json').write_text('{unfinished',encoding='utf-8')
    elif status=='invalid_utf8':
        (output/'status.json').write_bytes(b'\xff')
    elif status is not None:
        atomic_json(output/'status.json',{'status':status})
    manifest,coverage=report()
    assert manifest['status']=='complete' and manifest['matched_pairs']==2
    assert coverage.status=='complete' and coverage.pending_pairs==0


def test_complete_status_does_not_hide_missing_parts(checkpoint):
    output,frames,commit,report=checkpoint
    commit(frames[0])
    atomic_json(output/'status.json',{'status':'complete'})
    manifest,coverage=report()
    assert manifest['status']=='partial'
    assert coverage.status=='partial' and coverage.pending_pairs==1


def test_corrupt_part_is_rejected_even_with_complete_status(checkpoint):
    output,frames,commit,report=checkpoint
    for frame in frames:
        commit(frame)
    atomic_json(output/'status.json',{'status':'complete'})
    (output/'parts/s.parquet').write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='Checkpoint corruption'):
        report()


def test_equal_counts_do_not_hide_wrong_pair_identity(checkpoint):
    _,frames,commit,report=checkpoint
    commit(frames[0])
    commit(frames[1].assign(pair_id='other'))
    with pytest.raises(ValueError,match='outside selected plan'):
        report()


def test_pair_cannot_move_to_another_start(checkpoint):
    _,frames,commit,report=checkpoint
    commit(frames[0].assign(pair_id='p2'))
    commit(frames[1].assign(pair_id='p'))
    with pytest.raises(ValueError,match='differs from selected plan: start_id'):
        report()


@pytest.mark.parametrize('status,label', [('complete','СЕРИЯ ЗАВЕРШЕНА'),('partial','СЕРИЯ НЕ ЗАВЕРШЕНА')])
def test_cli_summary_uses_verified_report_and_lists_artifacts(tmp_path,capsys,status,label):
    from orbit_propagators.__main__ import print_results
    report=tmp_path/'reports/validation_100/comparison'
    atomic_json(report/'analysis_manifest.json',dict(status=status,matched_pairs=42))
    notebook=tmp_path/'notebooks/validation_100/comparison_ru.ipynb'
    print_results(tmp_path,'100',('comparison',),[notebook])
    output=capsys.readouterr().out
    assert label in output and '42' in output
    assert str(report/'report_ru.md') in output and str(notebook) in output
