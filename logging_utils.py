"""
Logging utilities to configure application logging using loguru
"""

from loguru import logger
from pathlib import Path
from datetime import datetime

# Configure log directory and file
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / f"app_{datetime.now().strftime('%Y%m%d')}.log"

# Remove default handlers to avoid duplicate logs
logger.remove()

# Console handler
logger.add(
    sink=lambda msg: print(msg, end=""),
    level="INFO",
    enqueue=True,
    backtrace=False,
    diagnose=False,
    colorize=True,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)

# File handler
logger.add(
    LOG_FILE,
    rotation="10 MB",
    retention="14 days",
    level="DEBUG",
    encoding="utf-8",
    enqueue=True,
    backtrace=True,
    diagnose=False,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {module}:{function}:{line} - {message}"
)

# Export logger for convenience
__all__ = ["logger"]

