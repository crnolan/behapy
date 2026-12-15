"""behapy: fibre photometry and behaviour, from raw recordings to event-related responses.

``__version__`` is the version of the installed package, read from its
metadata, and ``"unknown"`` when no ``behapy`` is installed, as for a
source tree that is run from its folder. A source tree that is run in an
environment where another ``behapy`` is installed reports the version of
that one. ``Dataset.preprocess`` records the value in the files it
writes (``behapy_version``); nothing compares it.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("behapy")
except PackageNotFoundError:
    __version__ = "unknown"

del PackageNotFoundError, version
