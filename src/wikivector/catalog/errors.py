"""Catalog errors expose stable causes without connection strings or credentials."""


class CatalogError(ValueError):
    """A catalog contract or operational precondition failed."""


class CatalogConflict(CatalogError):
    """An immutable key or idempotency key was reused for different content."""


class CatalogNotFound(CatalogError):
    """An explicitly named catalog record does not exist."""


class SchemaMismatch(CatalogError):
    """The database has not been explicitly migrated to this exact schema."""


class CatalogUnavailable(CatalogError):
    """PostgreSQL could not complete an operation; credentials are omitted."""


class LeaseLost(CatalogError):
    """The worker no longer owns a current, running, unexpired lease."""


class CommitUncertain(CatalogUnavailable):
    """Completion may be committed; read the job before deciding to retry."""
