"""Only documented pair-local dSGP4 failures are recoverable."""
class Sgp4FitFailure(ValueError):
    """Documented dSGP4 fit/linearization failure; not VCM unsuitability."""
    def __init__(self, reason: str, *, reason_code: str = 'element_fit_failed',
                 diagnostics: dict | None = None) -> None:
        super().__init__(reason)
        self.reason_code = reason_code
        self.diagnostics = diagnostics or {}
