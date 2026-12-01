"""Shared process transport; no scientific model is imported here."""
from __future__ import annotations
import multiprocessing as mp
import time
from pathlib import Path

class WorkerFailure(RuntimeError):
    """Process/runtime/model failure; never a skipped VCM pair."""
    def __init__(self, reason: str, diagnostics: dict | None = None) -> None:
        super().__init__(reason)
        self.diagnostics = diagnostics or {}

def initialize_vm(crash_dir: str) -> None:
    """Start one JVM with crash diagnostics; never restart it in this process."""
    import os
    import jdk4py
    import orekit_jpype
    os.environ['JAVA_HOME'] = str(jdk4py.JAVA_HOME)
    library = Path(jdk4py.JAVA_HOME) / ('bin/server/jvm.dll' if os.name == 'nt' else 'lib/server/libjvm.so')
    orekit_jpype.initVM(jvmpath=str(library), vmargs=f'-XX:ErrorFile={Path(crash_dir).as_posix()}/hs_err_pid%p.log')

class ProcessWorker:
    """Persistent spawn worker; its parent alone commits results."""
    def __init__(self, serve, output: Path, timeout_seconds: float, *arguments) -> None:
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.timeout_seconds = timeout_seconds
        self._closed = False
        (output/'crash_diagnostics').mkdir(parents=True, exist_ok=True)
        self.process = context.Process(target=serve,
            args=(child, *arguments, str((output/'crash_diagnostics').resolve())))
        self.process.start()
        child.close()
        try:
            self._receive()
        except BaseException:
            self.close(check_exit=False)
            raise

    def _receive(self) -> dict:
        started = time.monotonic()
        while True:
            if self.connection.poll(0.25):
                try:
                    result = self.connection.recv()
                except (EOFError, OSError) as exc:
                    raise WorkerFailure(f'Worker disconnected; exitcode={self.process.exitcode}') from exc
                if result['status'] == 'fatal':
                    raise WorkerFailure(result['reason'] + '\n' + result['traceback'], result.get('diagnostics'))
                return result
            if not self.process.is_alive():
                raise WorkerFailure(f'Worker terminated; exitcode={self.process.exitcode}')
            if time.monotonic() - started > self.timeout_seconds:
                raise WorkerFailure(f'Worker exceeded explicit timeout {self.timeout_seconds}s')

    def forecast(self, request: dict) -> dict:
        try:
            self.connection.send(request)
        except (EOFError, OSError) as exc:
            raise WorkerFailure('Worker request failed') from exc
        return self._receive()

    def close(self, *, check_exit: bool = True) -> None:
        """Stop once; an unacknowledged/abnormal exit is a scenario failure.

        Cleanup after an existing failure disables the exit check so it cannot
        replace the original diagnostic. No worker is restarted here.
        """
        if self._closed:
            return
        acknowledged = False
        if self.process.is_alive():
            try:
                self.connection.send({'stop': True})
                if self.connection.poll(5):
                    acknowledged = self.connection.recv().get('status') == 'stopped'
            except (EOFError, OSError):
                pass
            self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        self.connection.close()
        self._closed = True
        if check_exit and (not acknowledged or self.process.exitcode != 0):
            raise WorkerFailure(f'Worker shutdown failed; acknowledged={acknowledged}, exitcode={self.process.exitcode}')
