"""Centralized daily rotating logger for E:\检测仪."""

import logging
import os
from logging.handlers import TimedRotatingFileHandler


def setup_logging(logs_dir: str = "logs", level: int = logging.INFO) -> logging.Logger:
    os.makedirs(logs_dir, exist_ok=True)
    logger = logging.getLogger("flash_measure")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(threadName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = TimedRotatingFileHandler(
        os.path.join(logs_dir, "flash_measure.log"),
        when="midnight", interval=1, backupCount=30, encoding="utf-8",
    )
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"flash_measure.{name}")
