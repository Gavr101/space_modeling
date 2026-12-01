"""Real Windows/spawn regression: the parent must never start a JVM."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))


def main(output: Path) -> None:
    import jpype
    import numpy as np
    from orbit_propagators.config import load_config
    from orbit_propagators.data import load_sample
    from orbit_propagators.bstar import load_bstar
    from orbit_propagators.runner import run_model, read_parts
    from orbit_propagators.settings import ablation_scenarios
    from orbit_propagators.planning import dsgp4_model_provenance
    cfg, paths, _ = load_config(PROJECT/'experiment.json')
    obs, starts, pairs, manifest = load_sample(paths.vcm, '10')
    first = starts.groupby('norad_id', sort=False).head(1)
    ids = starts.start_id.iloc[:4].tolist() + first.loc[
        first.norad_id.isin([20169, 23715, 32263, 51000]), 'start_id'].tolist()
    starts = starts.set_index('start_id').loc[ids].reset_index()
    pairs = pairs.loc[pairs.start_id.isin(ids)]
    bstar, history = load_bstar(paths.bstar, '10', obs.reset_index(), manifest)
    assert not jpype.isJVMStarted()
    kwargs = dict(model='dsgp4', scenario='fit_lm', sample='10', obs=obs, starts=starts,
        pairs=pairs, paths=paths, forces=ablation_scenarios()['full'],
        integrator=cfg['integrator'], fit_settings=cfg['fit'], bstar=bstar,
        input_provenance=dict(vcm=manifest, bstar=history, dsgp4_model=dsgp4_model_provenance()),
        output=output, workers=4)
    run_model(**kwargs)
    frame, diagnostics = read_parts(output)
    assert len(diagnostics) == 8 and frame.status.eq('ok').all()
    assert len(frame) == len(pairs)
    assert not jpype.isJVMStarted(), 'Parent should receive plain data, without starting Java'
    original = {p.name: p.read_bytes() for p in (output/'parts').glob('*')}
    run_model(**kwargs)
    assert original == {p.name: p.read_bytes() for p in (output/'parts').glob('*')}
    result = dict(status='passed', workers=4, starts=len(starts), pairs=len(frame),
        parent_jvm_started=bool(jpype.isJVMStarted()), exact_resume=True,
        maximum_position_residual_m=max(m['diagnostics']['position_residual_m'] for m in diagnostics),
        maximum_velocity_residual_m_s=max(m['diagnostics']['velocity_residual_m_s'] for m in diagnostics))
    (output/'parallel_check.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
