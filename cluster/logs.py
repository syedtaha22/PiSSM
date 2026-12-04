"""
Logging setup shared by the orchestrator and worker daemons.

Text output suits a terminal. JSON output, one object per line, suits
log collectors such as journald forwarders and Loki.
"""

import json
import logging
import sys
import time

TEXT_FORMAT = "%(asctime)s %(levelname)-5s [%(name)s] %(message)s"


class JsonFormatter(logging.Formatter):
    """
    Formats each record as a single JSON object.
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        Render a record.

        Parameters
        ----------
        record : logging.LogRecord
            The record to format.

        Returns
        -------
        str
            A JSON object with time, level, logger, message and, when
            present, the exception text.
        """
        body = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            body["exc"] = self.formatException(record.exc_info)
        return json.dumps(body, ensure_ascii=False)


def configure_logging(fmt: str = "text", level: str = "INFO") -> None:
    """
    Set up the root logger.

    Parameters
    ----------
    fmt : str
        "text" or "json".
    level : str
        A logging level name such as "INFO" or "DEBUG".

    Raises
    ------
    ValueError
        If the format or level is not recognised.
    """
    if fmt not in ("text", "json"):
        raise ValueError(f"unknown log format '{fmt}'")
    numeric = logging.getLevelName(level.upper())
    if not isinstance(numeric, int):
        raise ValueError(f"unknown log level '{level}'")  # noqa: TRY004
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter() if fmt == "json" else logging.Formatter(TEXT_FORMAT)
    )
    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(numeric)
