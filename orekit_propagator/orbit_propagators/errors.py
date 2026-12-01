"""Диагностируемый локальный отказ подбора/области применимости dSGP4."""


class Sgp4FitFailure(ValueError):
    def __init__(self, reason: str, *, reason_code: str = 'element_fit_failed',
                 diagnostics: dict | None = None) -> None:
        super().__init__(reason)
        self.reason_code = reason_code
        self.diagnostics = diagnostics or {}
