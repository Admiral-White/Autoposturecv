# src/frameworks/registry.py
"""
Framework Registry
===================

Central registry for all available frameworks. Provides factory methods
for creating framework instances and managing enabled frameworks.
"""

from typing import Dict, List, Optional, Type, Set, Tuple
import logging

from .base import BaseFramework
from .modules.hipe_module import HIPEModule
from .adapters.rula_adapter import RULAFrameworkAdapter
from .adapters.reba_adapter import REBAFrameworkAdapter
from .adapters.ramp_adapter import RAMPFrameworkAdapter
from .adapters.wergonomics_adapter import WergonomicsAdapter

# Setup module logger
logger = logging.getLogger(__name__)


class FrameworkRegistry:
    """
    Central registry for all ergonomic assessment frameworks.

    This class maintains a mapping of framework names to their implementations
    and provides factory methods for creating instances.

    Example:
        >>> registry = FrameworkRegistry()
        >>> hipe = registry.get_framework('HIPE')
        >>> all_frameworks = registry.get_all_frameworks()
        >>> enabled = registry.get_enabled_frameworks(['HIPE', 'RULA'])
    """

    # Registry of available frameworks
    _frameworks: Dict[str, Type[BaseFramework]] = {
        'HIPE': HIPEModule,
        'RULA': RULAFrameworkAdapter,
        'REBA': REBAFrameworkAdapter,
        'RAMP': RAMPFrameworkAdapter,
        'WERGONOMICS': WergonomicsAdapter
    }

    # Framework dependencies (if any)
    _dependencies: Dict[str, List[str]] = {
        'HIPE': [],  # No dependencies
        'RULA': [],  # No dependencies
        'REBA': [],  # No dependencies
        'RAMP': [],  # No dependencies
        'WERGONOMICS': [],  # No dependencies
    }

    # Framework descriptions
    _descriptions: Dict[str, str] = {
        'HIPE': 'Research-grade exposure metrics (Arvidsson et al. 2021)',
        'RULA': 'Rapid Upper Limb Assessment - Upper body posture',
        'REBA': 'Rapid Entire Body Assessment - Whole body posture',
        'RAMP': 'Risk Assessment and Management Process - Manual handling',
        'WERGONOMICS': 'Industry-focused action level compliance (Wergonics AB)'
    }

    def __init__(self):
        """Initialize the framework registry."""
        self._instances: Dict[str, BaseFramework] = {}
        logger.debug(f"FrameworkRegistry initialized with {len(self._frameworks)} frameworks")

    @classmethod
    def get_framework_names(cls) -> List[str]:
        """
        Get list of all available framework names.

        Returns:
            Sorted list of framework names
        """
        return sorted(cls._frameworks.keys())

    @classmethod
    def get_framework_description(cls, name: str) -> Optional[str]:
        """
        Get description of a framework.

        Args:
            name: Framework name

        Returns:
            Description string or None if not found
        """
        return cls._descriptions.get(name)

    @classmethod
    def get_framework_class(cls, name: str) -> Optional[Type[BaseFramework]]:
        """
        Get framework class by name.

        Args:
            name: Framework name

        Returns:
            Framework class or None if not found
        """
        return cls._frameworks.get(name)

    def get_framework(self, name: str, config: Optional[Dict] = None) -> Optional[BaseFramework]:
        """
        Get or create a framework instance.

        Args:
            name: Framework name
            config: Optional configuration dictionary

        Returns:
            Framework instance or None if not found
        """
        # Check if already instantiated
        if name in self._instances:
            instance = self._instances[name]
            if config:
                instance.configure(config)
            return instance

        # Create new instance
        framework_class = self._frameworks.get(name)
        if not framework_class:
            logger.error(f"Framework '{name}' not found")
            return None

        try:
            instance = framework_class()
            if config:
                instance.configure(config)

            # Cache instance
            self._instances[name] = instance
            logger.debug(f"Created instance of {name} framework")

            return instance

        except Exception as e:
            logger.error(f"Failed to create {name} framework: {e}")
            return None

    def get_all_frameworks(self, config: Optional[Dict] = None) -> Dict[str, BaseFramework]:
        """
        Get instances of all available frameworks.

        Args:
            config: Optional configuration for all frameworks

        Returns:
            Dictionary mapping framework names to instances
        """
        frameworks = {}
        for name in self._frameworks.keys():
            instance = self.get_framework(name, config)
            if instance:
                frameworks[name] = instance
        return frameworks

    def get_enabled_frameworks(self,
                               enabled_names: List[str],
                               config: Optional[Dict] = None) -> Dict[str, BaseFramework]:
        """
        Get instances of enabled frameworks.

        Args:
            enabled_names: List of framework names to enable
            config: Optional configuration

        Returns:
            Dictionary of enabled framework instances
        """
        enabled = {}

        for name in enabled_names:
            if name not in self._frameworks:
                logger.warning(f"Unknown framework '{name}', ignoring")
                continue

            instance = self.get_framework(name, config)
            if instance:
                instance.enabled = True
                enabled[name] = instance

        logger.info(f"Enabled frameworks: {list(enabled.keys())}")
        return enabled

    def validate_framework_selection(self, enabled_names: List[str]) -> Tuple[bool, List[str]]:
        """
        Validate framework selection (check dependencies, conflicts).

        Args:
            enabled_names: List of framework names to validate

        Returns:
            Tuple of (is_valid, list of issues)
        """
        issues = []

        # Check for unknown frameworks
        for name in enabled_names:
            if name not in self._frameworks:
                issues.append(f"Unknown framework: {name}")

        # Check dependencies
        for name in enabled_names:
            deps = self._dependencies.get(name, [])
            for dep in deps:
                if dep not in enabled_names:
                    issues.append(f"Framework {name} requires {dep}")

        is_valid = len(issues) == 0
        return is_valid, issues

    def reset(self):
        """Reset all cached framework instances."""
        self._instances.clear()
        logger.debug("Framework registry reset")

    def __len__(self) -> int:
        """Get number of registered frameworks."""
        return len(self._frameworks)

    def __contains__(self, name: str) -> bool:
        """Check if framework exists."""
        return name in self._frameworks

    def __iter__(self):
        """Iterate over framework names."""
        return iter(self._frameworks.keys())

    def __repr__(self) -> str:
        """Detailed representation."""
        return f"<FrameworkRegistry frameworks={list(self._frameworks.keys())}>"