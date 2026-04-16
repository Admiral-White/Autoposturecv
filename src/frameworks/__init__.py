# src/frameworks/__init__.py
"""
Framework Module for AutoPostureCV
===================================

This module provides a modular architecture for different ergonomic assessment
frameworks. Each framework is implemented as a separate module that can be
enabled/disabled independently.

Supported Frameworks:
    - HIPE: Research-grade exposure metrics (Arvidsson et al. 2021)
    - RULA: Rapid Upper Limb Assessment (wrapped from existing)
    - REBA: Rapid Entire Body Assessment (wrapped from existing)
    - RAMP: Risk Assessment and Management Process (wrapped from existing)

Version: 1.0.0
"""

import logging
from typing import Dict, List, Optional

# Try relative imports first, fall back to absolute
try:
    from .base import BaseFramework
    from .registry import FrameworkRegistry
except ImportError:
    # Fall back to absolute imports if running as script
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.frameworks.base import BaseFramework
    from src.frameworks.registry import FrameworkRegistry

# Setup module logger
logger = logging.getLogger(__name__)

# Version info
__version__ = '1.0.0'

# Export main classes
__all__ = [
    'BaseFramework',
    'FrameworkRegistry',
]


# Optional: Convenience function to get all framework names
def get_available_frameworks() -> List[str]:
    """Get list of all available framework names."""
    return FrameworkRegistry.get_framework_names()


# Optional: Framework factory function
def create_framework(name: str, config: Optional[Dict] = None) -> Optional[BaseFramework]:
    """
    Create a framework instance by name.

    Args:
        name: Framework name (e.g., 'HIPE', 'RULA')
        config: Optional configuration dictionary

    Returns:
        Framework instance or None if not found
    """
    registry = FrameworkRegistry()
    return registry.get_framework(name, config)


# Log successful initialization
logger.debug(f"Frameworks module initialized v{__version__}")
logger.debug(f"Available frameworks: {get_available_frameworks()}")