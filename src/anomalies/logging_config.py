from __future__ import annotations

import logging
from logging.config import dictConfig


def configure_logging(level: int = logging.INFO) -> None:
    """
    Configure package-wide logging with structured output.
    """

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                    "level": level,
                }
            },
            "loggers": {
                "price_anomaly_classifier": {
                    "handlers": ["console"],
                    "level": level,
                    "propagate": False,
                }
            },
            "root": {
                "handlers": ["console"],
                "level": level,
            },
        }
    )
