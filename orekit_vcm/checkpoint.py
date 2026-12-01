"""Generation-based checkpoints: only the atomic pointer commits a generation."""
from __future__ import annotations
import json
import os
import shutil
import uuid
from pathlib import Path
import pandas as pd
from .data import file_sha256

def atomic_json(path: Path, value: dict) -> None:
    """Commit a JSON file after flushing its bytes; reader sees old or new content."""
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def save_checkpoint(output: Path, rows: list[dict], skipped: list[dict], state: dict, fingerprint: str) -> None:
    """Write tables + EKF state to a fresh generation, then switch the pointer.

    At most two committed generations are retained. Incomplete generations are
    ignored on resume; a failure before pointer replacement cannot mix tables.
    """
    root = output / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    previous = None
    if (output / 'checkpoint.json').exists():
        previous = json.loads((output / 'checkpoint.json').read_text('utf-8'))['generation']
    name = uuid.uuid4().hex
    generation = root / name
    generation.mkdir()
    for filename, values in (('pairs.parquet', rows), ('skipped.parquet', skipped)):
        pd.DataFrame(values if values else {'pair_id': []}).to_parquet(generation / filename, index=False)
        with (generation / filename).open('r+b') as stream:
            os.fsync(stream.fileno())
    atomic_json(generation / 'state.json', {'format': 4, 'fingerprint': fingerprint, **state,
        'tables_sha256': {n: file_sha256(generation / n) for n in ('pairs.parquet', 'skipped.parquet')}})
    atomic_json(output / 'checkpoint.json', {'format': 4, 'generation': name,
        'state_sha256': file_sha256(generation / 'state.json')})
    # Resolve every cleanup target within this run's checkpoint directory.
    for child in root.iterdir():
        if child.name not in (name, previous) and child.is_dir():
            if child.resolve().parent != root.resolve() or child.is_symlink():
                raise RuntimeError('Unsafe checkpoint cleanup target')
            shutil.rmtree(child)

def load_checkpoint(output: Path, fingerprint: str) -> tuple[list[dict], list[dict], dict]:
    """Load only a fully committed generation, checking code/data/config identity."""
    pointer = output / 'checkpoint.json'
    if not pointer.exists():
        return [], [], {'next_index': 0, 'current_key': None, 'previous_reference_id': None,
                        'posterior_state_si': None, 'posterior_covariance_si': None}
    commit = json.loads(pointer.read_text('utf-8'))
    generation = (output / 'checkpoints' / commit['generation']).resolve()
    if generation.parent != (output / 'checkpoints').resolve() or commit.get('format') != 4:
        raise RuntimeError('Invalid checkpoint pointer')
    if file_sha256(generation / 'state.json') != commit['state_sha256']:
        raise RuntimeError('Checkpoint state hash mismatch')
    state = json.loads((generation / 'state.json').read_text('utf-8'))
    if state.get('fingerprint') != fingerprint or state.get('format') != 4:
        raise RuntimeError('Incompatible checkpoint: data/code/config/runtime changed; choose a new results root')
    for name, digest in state['tables_sha256'].items():
        if file_sha256(generation / name) != digest:
            raise RuntimeError('Checkpoint table hash mismatch')
    return (pd.read_parquet(generation / 'pairs.parquet').to_dict('records'),
            pd.read_parquet(generation / 'skipped.parquet').to_dict('records'), state)
