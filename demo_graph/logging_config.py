"""Logging configuration with custom verbosity levels."""

import logging
import sys


# Define custom logging levels
V1_LEVEL = 15  # Function entry
V2_LEVEL = 12  # Conditionals/blocks
V3_LEVEL = 9   # Globals/minutiae

# Add custom levels to logging module
logging.addLevelName(V1_LEVEL, "V1")
logging.addLevelName(V2_LEVEL, "V2")
logging.addLevelName(V3_LEVEL, "V3")


def v1(self, message, *args, **kwargs):
    """Log a message at V1 level (function entry)."""
    if self.isEnabledFor(V1_LEVEL):
        self._log(V1_LEVEL, message, args, **kwargs)


def v2(self, message, *args, **kwargs):
    """Log a message at V2 level (conditionals/blocks)."""
    if self.isEnabledFor(V2_LEVEL):
        self._log(V2_LEVEL, message, args, **kwargs)


def v3(self, message, *args, **kwargs):
    """Log a message at V3 level (globals/minutiae)."""
    if self.isEnabledFor(V3_LEVEL):
        self._log(V3_LEVEL, message, args, **kwargs)


# Add methods to Logger class
logging.Logger.v1 = v1
logging.Logger.v2 = v2
logging.Logger.v3 = v3


def setup_logging(verbosity: int = 0):
    """Setup logging with custom verbosity levels.
    
    Args:
        verbosity: 0 = no verbose, 1 = V1, 2 = V1+V2, 3 = V1+V2+V3
    """
    # Determine the logging level based on verbosity
    if verbosity == 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = V1_LEVEL
    elif verbosity == 2:
        level = V2_LEVEL
    elif verbosity >= 3:
        level = V3_LEVEL
    else:
        level = logging.WARNING
    
    # Configure logging
    logging.basicConfig(
        level=level,
        format='%(levelname)s: %(message)s',
        stream=sys.stderr,
        force=True  # Override any existing configuration
    )
    
    logger = logging.getLogger(__name__)
    if verbosity >= 1:
        logger.v1(f"Verbose logging enabled: V1{' + V2' if verbosity >= 2 else ''}{' + V3' if verbosity >= 3 else ''}")
    
    return logger

