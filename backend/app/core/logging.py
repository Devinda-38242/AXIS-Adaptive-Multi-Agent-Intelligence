
import logging
import sys

from app.core.config import settings


def setup_logging() -> None:
    """
    Configure application-wide logging.
    """

    log_level = (
        logging.DEBUG if settings.DEBUG else logging.INFO
    )

    logging.basicConfig(
        level=log_level,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """
    Return a named application logger.
    """

    return logging.getLogger(name)
