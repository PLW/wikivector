"""Immutable, root-independent artifact storage.

Backends are imported explicitly so core configuration and doctor checks do not
acquire a storage root, filesystem lock, model, or database connection.
"""
