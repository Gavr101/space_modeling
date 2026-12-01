"""Exercise the real worker/result serialization boundary, not a mocked pool."""
import json
from pathlib import Path
import subprocess
import sys


def test_dsgp4_four_workers_without_parent_jvm_and_exact_resume(tmp_path):
    project = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-X', 'utf8', '-u',
               str(project/'tests/helpers/dsgp4_parallel_case.py'), str(tmp_path/'parallel')]
    completed = subprocess.run(command, cwd=project, capture_output=True,
                               text=True, encoding='utf-8', timeout=180)
    assert completed.returncode == 0, completed.stdout+'\n'+completed.stderr
    result = json.loads((tmp_path/'parallel/parallel_check.json').read_text('utf-8'))
    assert result['status'] == 'passed'
    assert result['workers'] == 4 and result['starts'] == 8
    assert not result['parent_jvm_started']
    assert result['exact_resume']
