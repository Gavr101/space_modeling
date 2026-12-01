"""Static EGM2008 truncations and their numerical convergence check."""
from dataclasses import replace

from .settings import ForceSettings


def gravity_scenarios() -> dict[str, ForceSettings]:
    full = ForceSettings()
    return {f'gravity_{n}x{n}': replace(full, gravity_degree=n, gravity_order=n)
            for n in (10, 20, 30, 40, 50)}


def run_gravity_convergence(cfg, paths, output, *, sample, obs, starts, pairs, inputs, initial_step):
    """Check the first start per spacecraft at the baseline step and half step."""
    import numpy as np
    import pandas as pd
    from .provenance import atomic_json
    from .runner import read_parts, run_model
    from .storage import atomic_output

    starts = starts.groupby('norad_id', sort=False).head(1)
    pairs = pairs.loc[pairs.start_id.isin(starts.start_id)]
    scenarios = gravity_scenarios()
    limits = cfg['convergence']
    initial_step = float(initial_step)
    levels = []
    columns = [f'predicted_{j}_si' for j in range(6)]

    def compute(step):
        states = {}
        for name, forces in scenarios.items():
            folder = output / f'max_step_{step:g}s' / name
            run_model(model='orekit', scenario=name, sample=sample, obs=obs, starts=starts,
                      pairs=pairs, paths=paths, forces=forces, bstar=None,
                      integrator={**cfg['integrator'], 'max_step_seconds': step},
                      fit_settings=cfg['fit'], input_provenance=inputs,
                      output=folder, workers=cfg['workers'])
            frame, _ = read_parts(folder)
            frame = frame.set_index('pair_id').loc[pairs.pair_id]
            states[name] = frame[columns].to_numpy()
            if not frame.status.eq('ok').all() or not np.isfinite(states[name]).all():
                raise RuntimeError(f'Gravity convergence pilot failed for {name} at step {step:g} s')
        return states

    step = initial_step
    coarse = compute(step)
    for _ in range(limits['maximum_halvings']):
        finer = step / 2
        if finer < cfg['integrator']['min_step_seconds']:
            break
        fine = compute(finer)
        rows = []
        for name in scenarios:
            delta = coarse[name] - fine[name]
            rows.append(pairs[['pair_id', 'norad_id', 'horizon_s']].assign(
                sample=sample, scenario=name,
                position_sensitivity_m=np.linalg.norm(delta[:, :3], axis=1),
                velocity_sensitivity_m_s=np.linalg.norm(delta[:, 3:], axis=1)))
        table = pd.concat(rows, ignore_index=True)
        dr = float(table.position_sensitivity_m.max())
        dv = float(table.velocity_sensitivity_m_s.max())
        passed = dr <= limits['position_threshold_m'] and dv <= limits['velocity_threshold_m_s']
        levels.append(dict(coarse_max_step_seconds=step, fine_max_step_seconds=finer,
                           position_sensitivity_m=dr, velocity_sensitivity_m_s=dv, passed=passed))
        if passed:
            with atomic_output(output / 'accepted_sensitivity.csv') as temp:
                table.to_csv(temp, index=False)
            result = dict(status='passed', accepted_max_step_seconds=step,
                          verified_against_max_step_seconds=finer, levels=levels,
                          pilot_start_scenarios=len(starts) * len(scenarios),
                          position_threshold_m=limits['position_threshold_m'],
                          velocity_threshold_m_s=limits['velocity_threshold_m_s'])
            atomic_json(output / 'convergence.json', result)
            return result
        coarse, step = fine, finer
    atomic_json(output / 'convergence.json', dict(status='failed', levels=levels))
    raise RuntimeError('Gravity ablation convergence thresholds not met')
