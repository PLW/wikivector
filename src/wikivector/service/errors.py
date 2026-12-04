"""Stable application conditions translated by both CLI and HTTP adapters."""


class ServiceNotReady(ValueError):
    """A required serving dependency or release validation is unavailable."""


class SelectionIncomplete(ValueError):
    """Only an accepted complete selection can expose result files."""
