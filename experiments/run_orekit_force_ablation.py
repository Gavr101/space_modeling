"""One-at-a-time отключение сил Orekit с matched-pair итогами."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from orekit_vcm.analysis import save_scenario_comparison
from orekit_vcm.config import ForceScenario
from experiments.run_orekit_full_baseline import add_run_arguments, run_arguments, run_experiment

FIELDS = ("drag", "sun", "moon", "srp", "earth_radiation", "solid_tides", "ocean_tides", "relativity")


def main() -> None:
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    parser.add_argument("--forces", nargs="+", choices=FIELDS, default=FIELDS)
    args = parser.parse_args()
    control = ForceScenario(name="ablation_full_70x70")
    scenarios = {control.name: run_experiment(
        args.sample, control, **run_arguments(args), include_sgp4=False,
    )}
    for field in args.forces:
        scenario = replace(control, name=f"without_{field}", **{field: False})
        scenarios[scenario.name] = run_experiment(
            args.sample, scenario, **run_arguments(args), include_sgp4=False,
        )
    comparison_dir = args.results_root / f"validation_{args.sample}" / "force_ablation"
    if args.max_pairs is not None or args.start_pair != 1:
        comparison_dir /= f"debug_from_{args.start_pair}_count_{args.max_pairs or 'all'}"
    if args.pair_ids:
        import hashlib
        comparison_dir /= 'debug_ids_' + hashlib.sha256(':'.join(sorted(args.pair_ids)).encode()).hexdigest()[:12]
    if args.stop_after_pairs is not None:
        return
    save_scenario_comparison(scenarios, comparison_dir)


if __name__ == "__main__":
    main()
