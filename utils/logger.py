"""
Logger Utility Module
Configures logging for the legal document ETL pipeline.

Uses loguru as the primary logging backend with an InterceptHandler that
routes all stdlib logging.getLogger() calls through loguru. This ensures
every module in the pipeline benefits from loguru's features (structured
output, rotation, colored console) regardless of which logger they import.
"""

import sys
import logging
from loguru import logger
import os


class InterceptHandler(logging.Handler):
    """
    Intercept stdlib logging calls and route them through loguru.
    
    This allows modules that use `logging.getLogger(__name__)` to have
    their output formatted, rotated, and colored by loguru automatically.
    """
    
    def emit(self, record):
        # Get corresponding Loguru level if it exists
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        
        # Find caller from where the logged message originated
        frame, depth = sys._getframe(6), 6
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1
        
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def setup_logger(config=None):
    """
    Setup logger configuration for the pipeline.
    
    Configures loguru sinks (console + file) and installs an InterceptHandler
    on the stdlib root logger so that all modules using logging.getLogger()
    are routed through loguru.
    
    Args:
        config: Optional logger configuration dictionary
    """
    # Remove default loguru handler
    logger.remove()
    
    # Get configuration
    if config is None:
        config = {
            'level': 'INFO',
            'format': "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        }
    
    # Add stdout handler
    logger.add(
        sys.stdout,
        format=config.get('format', "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"),
        level=config.get('level', 'INFO'),
        colorize=True
    )
    
    # Add file handler
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    logger.add(
        os.path.join(log_dir, "pipeline_{time:YYYY-MM-DD}.log"),
        format=config.get('format', "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"),
        level=config.get('level', 'DEBUG'),
        rotation="00:00",  # Rotate at midnight
        retention="30 days",  # Keep logs for 30 days
        compression="zip"
    )
    
    # Install InterceptHandler on the stdlib root logger so that
    # all logging.getLogger(__name__) calls are routed through loguru
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    
    logger.info("Logger setup complete (stdlib logging intercepted by loguru)")


# Convenience function to get logger instance
def get_logger(name: str):
    """
    Get a logger instance for a specific module
    
    Args:
        name: Name of the module
        
    Returns:
        Logger instance
    """
    return logger.bind(name=name)