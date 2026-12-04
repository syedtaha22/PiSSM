"""
Tests for the logging setup.

Covers JSON records (fields, exception text, non-ASCII text), the text
format, and rejection of unknown formats and levels.
"""

import json
import logging

import pytest

from cluster.logs import JsonFormatter, configure_logging


def record(msg="hello %s", args=("world",), level=logging.INFO, exc_info=None):
    """
    Build a log record.

    Parameters
    ----------
    msg : str
        Message format.
    args : tuple
        Message arguments.
    level : int
        Logging level.
    exc_info : tuple or None
        Exception information.

    Returns
    -------
    logging.LogRecord
        The record.
    """
    return logging.LogRecord("pissm.test", level, __file__, 1, msg, args, exc_info)


def test_json_record_has_the_expected_fields():
    """
    A record becomes one JSON object with time, level, logger and message.
    """
    out = json.loads(JsonFormatter().format(record()))

    assert (
        out["level"] == "INFO"
        and out["logger"] == "pissm.test"
        and out["msg"] == "hello world"
    )
    assert out["ts"].endswith("Z") and "exc" not in out


def test_exception_text_is_included():
    """
    An exception is rendered into the record.
    """
    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        out = json.loads(JsonFormatter().format(record(exc_info=sys.exc_info())))

    assert "ValueError: boom" in out["exc"]


def test_non_ascii_text_is_kept():
    """
    Messages are not escaped to ASCII.
    """
    assert "café" in JsonFormatter().format(record("café", ()))


def test_configure_json_writes_parseable_lines(capsys):
    """
    After configuring JSON output, log lines on stderr parse as JSON.
    """
    configure_logging("json", "INFO")
    logging.getLogger("pissm.test").info("started %d", 3)

    line = capsys.readouterr().err.strip().splitlines()[-1]

    assert json.loads(line)["msg"] == "started 3"


def test_level_filters_messages(capsys):
    """
    Messages below the configured level are dropped.
    """
    configure_logging("text", "WARNING")
    logging.getLogger("pissm.test").info("quiet")
    logging.getLogger("pissm.test").warning("loud")

    err = capsys.readouterr().err

    assert "loud" in err and "quiet" not in err


@pytest.mark.parametrize("fmt,level", [("xml", "INFO"), ("text", "LOUD")])
def test_unknown_values_are_rejected(fmt, level):
    """
    An unknown format or level raises ValueError.

    Parameters
    ----------
    fmt : str
        Format name.
    level : str
        Level name.
    """
    with pytest.raises(ValueError):
        configure_logging(fmt, level)
