"""Persistent isolated Orekit worker; the parent owns committed results."""
from __future__ import annotations
import os
import traceback
from pathlib import Path
import numpy as np
from .process_worker import ProcessWorker, WorkerFailure, initialize_vm
from .config import ForceScenario
from .orekit_backend import StrictOrekitBackend, VcmPhysicalParameters

CHAIN_POLICY = {'version': 1, 'scope': 'NORAD + passive segment',
    'local_failures': ['Orekit POINT_INSIDE_ELLIPSOID in EKF prior only',
                       'nonfinite EKF forecast', 'singular EKF factor', 'nonfinite EKF arithmetic'],
    'direct_failure': 'fatal', 'unknown_failure': 'fatal',
    'continuation': 'direct forecasts continue; EKF restarts only on independent chain'}

def _inside_ellipsoid(exc: Exception) -> bool:
    """Match the Java error specifier, never exception-message substrings."""
    from org.orekit.errors import OrekitException, OrekitMessages
    return isinstance(exc, OrekitException) and exc.getSpecifier() == OrekitMessages.POINT_INSIDE_ELLIPSOID

def _serve(connection, scenario: dict, crash_dir: str) -> None:
    """Serve sequential forecasts until stop; no JVM restart or swallowed system error."""
    stage = 'initialization'
    request = {}
    try:
        initialize_vm(crash_dir)
        connection.send({'status': 'ready'})
        while True:
            request = connection.recv()
            if request.get('stop'):
                connection.send({'status': 'stopped'})
                break
            stage = 'request'
            if request.get('_inject') == 'crash':
                os._exit(79)
            if request.get('_inject') == 'error':
                raise RuntimeError('Injected worker runtime failure')
            parameters = VcmPhysicalParameters(**request['parameters'])
            backend = StrictOrekitBackend(ForceScenario(**scenario), parameters)
            stage = 'raw_vcm_direct_propagation'
            # Establish independently that the VCM/model is computable first.
            direct = backend.propagate_state(request['raw_state'], request['epoch'], request['horizon'])
            result = {'status': 'ok',
                      'direct': direct, 'active_forces': backend.last_active_forces}
            if request.get('ekf_enabled', True):
                stage = 'ekf_prior_propagation'
                try:
                    predicted, transition = backend.propagate_with_transition(
                        request['state'], request['epoch'], request['horizon'])
                except Exception as exc:
                    if not _inside_ellipsoid(exc):
                        raise
                    result['ekf_failure'] = {'reason_code': 'ekf_inside_ellipsoid',
                        'reason': str(exc), 'traceback': traceback.format_exc(), 'stage': stage}
                else:
                    if predicted.shape != (6,) or transition.shape != (6, 6):
                        raise RuntimeError('Invalid EKF forecast shape')
                    if not np.isfinite(predicted).all() or not np.isfinite(transition).all():
                        result['ekf_failure'] = {'reason_code': 'ekf_nonfinite_forecast',
                            'reason': 'Nonfinite EKF state or STM', 'stage': stage}
                    else:
                        result.update(predicted=predicted, transition=transition)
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
        # Avoid JPype/Python shutdown callback hazards. Only parent commits results.
        os._exit(0)

class ForecastWorker(ProcessWorker):
    """Orekit-only worker: it never imports PyTorch, dSGP4 or B* inputs."""
    def __init__(self, scenario: ForceScenario, output: Path,
                 timeout_seconds: float = 3600.0) -> None:
        super().__init__(_serve, output, timeout_seconds, scenario.as_dict())
