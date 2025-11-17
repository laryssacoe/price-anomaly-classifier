"""Price anomaly classifier package."""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("price-anomaly-classifier")
except PackageNotFoundError:  # pragma: no cover - during local development
    __version__ = "0.1.0"

__all__ = ["__version__"]
