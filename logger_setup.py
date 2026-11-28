"""logger_setup.py -- structured logging to the console AND a rotating file.

Every module calls get_logger("name") to log, and log_event("event_name", key=value, ...)
to write one greppable line such as:
    tool_call | {"tool": "update_news_csv", "status": "inserted", "article_id": 2}
"""
import json  # turns the key=value pairs into one JSON string
import logging  # Python's built-in logging library
import sys  # needed to make the console accept the rupee sign and other Unicode
from logging.handlers import RotatingFileHandler  # file handler that rotates when it gets big

import config  # our settings (paths, level, rotation size)

_ROOT_NAME = "finagent"  # all our loggers live under this name, e.g. finagent.scraper


def setup_logging() -> None:
    """Create the console + rotating-file handlers once. Safe to call twice."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)  # make logs/ folder if missing
    root = logging.getLogger(_ROOT_NAME)  # parent logger for the whole app
    if root.handlers:  # already configured (e.g. called twice)?
        return  # then do nothing, to avoid duplicate log lines
    root.setLevel(config.LOG_LEVEL)  # INFO by default, DEBUG if you change config
    root.propagate = False  # do not also send to Python's root logger (prevents double printing)

    formatter = logging.Formatter(  # one line layout used by BOTH handlers
        "%(asctime)s | %(levelname)-8s | %(name)-18s | %(threadName)-10s | %(message)s"
    )

    try:  # Windows consoles often default to cp1252, which cannot print Unicode
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # switch console to UTF-8
    except Exception:  # some environments (IDE consoles) do not allow reconfigure
        pass  # ignore: logging still works, odd characters just show as '?'

    console = logging.StreamHandler(sys.stdout)  # handler 1: print to the terminal
    console.setFormatter(formatter)  # apply the line layout
    root.addHandler(console)  # attach it

    file_handler = RotatingFileHandler(  # handler 2: write to logs/agent_activity.log
        config.LOG_PATH,  # file location
        maxBytes=config.LOG_MAX_BYTES,  # rotate after this many bytes
        backupCount=config.LOG_BACKUP_COUNT,  # how many old files to keep
        encoding="utf-8",  # always UTF-8 on disk
    )
    file_handler.setFormatter(formatter)  # same layout as the console
    root.addHandler(file_handler)  # attach it


def get_logger(name: str) -> logging.Logger:
    """Return a child logger such as finagent.scraper."""
    return logging.getLogger(f"{_ROOT_NAME}.{name}")  # children inherit the handlers


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """Write one structured line: 'event | {json fields}'."""
    payload = json.dumps(fields, ensure_ascii=False, default=str)  # default=str handles datetimes/paths
    logger.log(level, "%s | %s", event, payload)  # %-style args let logging skip work if level is off
