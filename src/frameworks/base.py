# src/frameworks/base.py
"""
Abstract Base Classes for Framework Modules
============================================

Defines the interface that all framework modules must implement.
Ensures consistent behavior across different assessment methods.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Setup module logger
logger = logging.getLogger(__name__)


class BaseFramework(ABC):
    """
    Abstract base class for all ergonomic assessment frameworks.

    Each framework implementation must inherit from this class and
    implement all abstract methods. This ensures consistent behavior
    across different assessment methods.

    Attributes:
        name (str): Framework name (e.g., 'HIPE', 'RULA')
        version (str): Framework version
        config (dict): Configuration settings for this framework
        enabled (bool): Whether this framework is enabled
    """

    def __init__(self):
        """Initialize the base framework with default settings."""
        self._name: str = self.__class__.__name__.replace('Framework', '').upper()
        self._version: str = "1.0.0"
        self._config: Dict[str, Any] = {}
        self._enabled: bool = True
        self._required_angles: List[str] = []
        self._optional_angles: List[str] = []

        logger.debug(f"Initialized {self.name} framework (v{self.version})")

    @property
    def name(self) -> str:
        """Get framework name."""
        return self._name

    @property
    def version(self) -> str:
        """Get framework version."""
        return self._version

    @property
    def enabled(self) -> bool:
        """Check if framework is enabled."""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        """Enable or disable framework."""
        self._enabled = value
        logger.debug(f"{self.name} framework {'enabled' if value else 'disabled'}")

    @property
    def config(self) -> Dict[str, Any]:
        """Get framework configuration."""
        return self._config.copy()

    @property
    def required_angles(self) -> List[str]:
        """Get list of required angle columns."""
        return self._required_angles.copy()

    @property
    def optional_angles(self) -> List[str]:
        """Get list of optional angle columns."""
        return self._optional_angles.copy()

    def configure(self, config: Dict[str, Any]) -> None:
        """
        Configure framework with settings from config file.

        Args:
            config: Configuration dictionary (usually from YAML)
        """
        self._config.update(config)
        self._load_framework_config()
        logger.debug(f"{self.name} framework configured with {len(config)} settings")

    @abstractmethod
    def _load_framework_config(self) -> None:
        """
        Load framework-specific configuration.

        This method should be overridden by child classes to extract
        their specific settings from the config dictionary.
        """
        pass

    @abstractmethod
    def analyze(self,
                angles_df: pd.DataFrame,
                velocity_df: Optional[pd.DataFrame] = None,
                metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run framework analysis on angle data.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: Optional DataFrame with angular velocities
            metadata: Optional metadata about the analysis (fps, calibration, etc.)

        Returns:
            Dictionary containing analysis results with standardized structure:
            {
                'framework': str,           # Framework name
                'version': str,              # Framework version
                'timestamp': str,             # ISO timestamp
                'metrics': dict,               # Framework-specific metrics
                'action_levels': dict,          # Action level flags
                'exports': dict,                 # Data for CSV export
                'metadata': dict                   # Analysis metadata
            }
        """
        pass

    def validate_angles(self, angles_df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate that required angles are present in the DataFrame.

        Args:
            angles_df: DataFrame to validate

        Returns:
            Tuple of (is_valid, list of missing angles)
        """
        missing = []

        # Check for required angles
        for angle in self._required_angles:
            if angle not in angles_df.columns:
                missing.append(angle)

        if missing:
            logger.warning(f"{self.name} framework missing required angles: {missing}")
            return False, missing

        return True, []

    def get_visualization_types(self) -> List[str]:
        """
        Get list of visualization types this framework supports.

        Returns:
            List of visualization type identifiers
        """
        return []

    def get_report_sections(self) -> List[str]:
        """
        Get list of report sections this framework provides.

        Returns:
            List of section identifiers
        """
        return []

    def __str__(self) -> str:
        """String representation."""
        return f"{self.name} Framework v{self.version}"

    def __repr__(self) -> str:
        """Detailed representation."""
        return f"<{self.name}Framework enabled={self.enabled} config={len(self._config)}>"