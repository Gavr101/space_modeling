"""Shared selection of the immutable explicit pair plan; never rebuild pairs."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
from .data import VcmPair

def select_pairs(pairs: list[VcmPair], start_pair: int, max_pairs: int | None,
                 pair_ids: list[str] | None) -> list[VcmPair]:
    """Keep original order and reject unknown/duplicate requested identities."""
    if start_pair < 1 or (max_pairs is not None and max_pairs < 1):
        raise ValueError('Selection parameters must be positive')
    if pair_ids:
        if max_pairs is not None or start_pair != 1:
            raise ValueError('pair_ids cannot be combined with start_pair/max_pairs')
        chosen = set(pair_ids)
        if len(chosen) != len(pair_ids) or chosen - {p.pair_id for p in pairs}:
            raise ValueError('Unknown/duplicate pair_ids')
        result = [p for p in pairs if p.pair_id in chosen]
    else:
        result = pairs[start_pair-1:None if max_pairs is None else start_pair-1+max_pairs]
    if not result:
        raise ValueError('No pairs selected')
    return result

def selection_output(output: Path, selected: list[VcmPair], start_pair: int,
                     max_pairs: int | None, pair_ids: list[str] | None) -> Path:
    """Separate debugging selections from complete runs."""
    if pair_ids:
        return output/('debug_ids_'+hashlib.sha256(':'.join(p.pair_id for p in selected).encode()).hexdigest()[:12])
    if start_pair != 1 or max_pairs is not None:
        return output/f'debug_from_{start_pair}_count_{len(selected)}'
    return output

def add_selection_arguments(parser: argparse.ArgumentParser, results_root: Path, sample: str = '10') -> None:
    """Identical selection/checkpoint controls for the independent models."""
    parser.add_argument('--sample', choices=('10', '100'), default=sample)
    parser.add_argument('--data-root', type=Path, default=Path('data/vcm/orekit_ekf_v2'))
    parser.add_argument('--results-root', type=Path, default=results_root)
    parser.add_argument('--max-pairs', type=int)
    parser.add_argument('--start-pair', type=int, default=1)
    parser.add_argument('--pair-ids', nargs='+')
    parser.add_argument('--checkpoint-every', type=int, default=20)
    parser.add_argument('--worker-timeout-seconds', type=float, default=3600)
    parser.add_argument('--stop-after-pairs', type=int)
