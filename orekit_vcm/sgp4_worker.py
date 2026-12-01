"""Independent persistent dSGP4 worker; Orekit is used only for frames."""
from __future__ import annotations
import os
import traceback
import numpy as np
from pathlib import Path
from .process_worker import ProcessWorker, initialize_vm
from .sgp4_errors import Sgp4FitFailure

def _serve(connection, crash_dir: str) -> None:
    """Known model refusals are local; process/unknown failures are fatal."""
    request = {}
    stage = 'initialization'
    try:
        initialize_vm(crash_dir)
        import torch
        import dsgp4
        from .dsgp4_backend import fit_and_propagate
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        connection.send({'status': 'ready'})
        while True:
            request = connection.recv()
            if request.get('stop'):
                connection.send({'status': 'stopped'})
                break
            stage = 'dsgp4_fit_and_propagation'
            if request.get('_inject') == 'crash':
                os._exit(79)
            if request.get('_inject') == 'error':
                raise RuntimeError('Injected dSGP4 worker failure')
            result = {'status': 'ok', 'sgp4_fit_method': request['sgp4_fit_method'],
                      'bstar_input': request['bstar_input']}
            info = {}
            if request['bstar_input']['bstar_status'] != 'available':
                result['sgp4_unavailable'] = request['bstar_input']['bstar_reason_code']
            else:
                try:
                    result['sgp4'] = fit_and_propagate(request['raw_state'], request['raw_covariance'],
                        request['epoch'], request['horizon'], request['norad_id'],
                        bstar=request['bstar_input']['bstar_per_earth_radius'],
                        fit_method=request['sgp4_fit_method'], diagnostics=info)
                    result['sgp4_covariance_root'] = np.array(info['covariance_root_eme2000_si'])
                except Sgp4FitFailure as exc:
                    result.update(sgp4_failure=str(exc), sgp4_failure_code=exc.reason_code)
                    info.update(exc.diagnostics)
            result['sgp4_fit_diagnostics'] = info
            connection.send(result)
    except BaseException as exc:
        try:
            connection.send({'status': 'fatal', 'reason': f'{type(exc).__name__}: {exc}',
                'traceback': traceback.format_exc(), 'diagnostics': {'stage': stage,
                    'pair_id': request.get('pair_id'), 'norad_id': request.get('norad_id')}})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()
        os._exit(0)

class Sgp4Worker(ProcessWorker):
    """One independent process and JVM for this dSGP4 scenario."""
    def __init__(self, output: Path, timeout_seconds: float = 3600.) -> None:
        super().__init__(_serve, output, timeout_seconds)
