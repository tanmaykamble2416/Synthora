"""Central logging configuration."""

import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
HTTP_CLIENT_LOGGERS = ("httpx2", "httpx")


def configure_logging(level: str) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, force=True)
    # SQLAlchemy is very chatty at INFO; SQL echo is controlled by DB_ECHO instead.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    # The HTTP client logs every request URL at INFO (LLM provider, GROBID). Keep only its warnings.
    # The installed package is httpx2 (logger "httpx2"); "httpx" covers the upstream package name.
    for name in HTTP_CLIENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
