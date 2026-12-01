"""EGM2008 degree/order sweep с фиксированными остальными силами."""

from __future__ import annotations

import argparse
from pathlib import Path

from orekit_vcm.analysis import save_scenario_comparison
from orekit_vcm.config import ForceScenario
from experiments.run_orekit_full_baseline import add_run_arguments, run_arguments, run_experiment

GRAVITY_LEVELS = (70, 60, 50, 20, 10, 5, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    parser.add_argument("--levels", type=int, nargs="+", default=GRAVITY_LEVELS)
    args = parser.parse_args()
    invalid = set(args.levels) - set(GRAVITY_LEVELS)
    if invalid:
        parser.error(f"Unknown gravity levels: {sorted(invalid)}")
    scenarios = {}
    for level in args.levels:
        scenario = ForceScenario(name=f"gravity_{level}x{level}", gravity_degree=level, gravity_order=level)
        scenarios[scenario.name] = run_experiment(
            args.sample, scenario, **run_arguments(args), include_sgp4=False,
        )
    if len(scenarios) > 1:
        comparison_dir = args.results_root / f"validation_{args.sample}" / "gravity_sweep"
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
