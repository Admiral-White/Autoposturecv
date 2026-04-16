# src/orchestration/orchestrator.py
"""
Framework Orchestrator
=======================

Coordinates the execution of multiple frameworks and manages the
analysis pipeline. Ensures proper data flow and result aggregation.
"""

from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
from pathlib import Path
import json
import numpy as np
import logging
from datetime import datetime

from src.frameworks import FrameworkRegistry
from src.biomechanics import BiomechanicsCalculator
from src.utils import load_config, ensure_dir

# Setup module logger
logger = logging.getLogger(__name__)


class FrameworkOrchestrator:
    """
    Orchestrates the execution of multiple ergonomic frameworks.

    This class manages the entire analysis pipeline, from loading data
    to running enabled frameworks and aggregating results. It ensures
    that each framework receives the data it needs and that results
    are properly saved and combined.

    Example:
        >>> orchestrator = FrameworkOrchestrator('config/default.yaml')
        >>> orchestrator.set_enabled_frameworks(['HIPE', 'RULA'])
        >>> results = orchestrator.run_analysis(angles_df, 'output/', 'video1')
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the orchestrator.

        Args:
            config_path: Path to configuration file (optional)
        """
        # Load configuration
        self.config = load_config(config_path) if config_path else {}
        logger.info(f"Loaded configuration from {config_path if config_path else 'defaults'}")

        # Initialize components
        self.registry = FrameworkRegistry()
        self.biomechanics = BiomechanicsCalculator(self.config)

        # State
        self.enabled_frameworks: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}
        self.angles_df: Optional[pd.DataFrame] = None
        self.velocity_df: Optional[pd.DataFrame] = None

        logger.info("✅ FrameworkOrchestrator initialized")

    def set_enabled_frameworks(self, framework_names: List[str]) -> None:
        """
        Set which frameworks to enable for analysis.

        Args:
            framework_names: List of framework names to enable
        """
        # Validate framework selection
        is_valid, issues = self.registry.validate_framework_selection(framework_names)
        if not is_valid:
            for issue in issues:
                logger.warning(f"Framework selection issue: {issue}")

        # Get framework instances
        self.enabled_frameworks = self.registry.get_enabled_frameworks(
            framework_names,
            self.config
        )

        logger.info(f"🔧 Enabled frameworks: {', '.join(self.enabled_frameworks.keys())}")

    def load_angle_data(self, angles_df: pd.DataFrame) -> None:
        """
        Load and prepare angle data for analysis.

        Args:
            angles_df: DataFrame with angle time series
        """
        self.angles_df = angles_df.copy()

        # Calculate velocities if needed
        if self._velocity_needed():
            fps = self._get_fps()
            self.velocity_df = self.biomechanics.calculate_velocity_series(
                self.angles_df, fps
            )
            logger.debug(f"Calculated velocities for {len(self.velocity_df.columns)} joints")

        logger.info(f"Loaded angle data: {len(self.angles_df)} frames, "
                    f"{len([c for c in self.angles_df.columns if '_angle' in c])} joints")

    def _velocity_needed(self) -> bool:
        """
        Check if any enabled framework needs velocity data.

        Returns:
            True if velocity data is needed
        """
        # Check if any framework has velocity in their metrics
        # This is a simplified check - frameworks that need velocity
        # will have it in their required data
        for framework in self.enabled_frameworks.values():
            if hasattr(framework, 'requires_velocity') and framework.requires_velocity:
                return True
        return False

    def _get_fps(self) -> float:
        """
        Get frames per second from config or estimate.

        Returns:
            Frames per second
        """
        # Try from config
        fps = self.config.get('system', {}).get('fps', 30)

        # Try to estimate from timestamps
        if self.angles_df is not None and 'timestamp' in self.angles_df.columns:
            time_diff = self.angles_df['timestamp'].diff().median()
            if time_diff and time_diff > 0:
                fps = float(1.0 / time_diff)

        return fps

    def run_analysis(self,
                     angles_df: pd.DataFrame,
                     output_dir: str,
                     video_name: str,
                     metadata: Optional[Dict] = None,
                     velocity_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Run analysis for all enabled frameworks.

        Args:
            angles_df: DataFrame with angle time series
            output_dir: Output directory for results
            video_name: Base name for output files
            metadata: Optional metadata (calibration, fps, etc.)
            velocity_df: Optional pre-calculated velocity data

        Returns:
            Combined results from all frameworks
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"🚀 Starting framework analysis for {video_name}")
        logger.info(f"{'=' * 60}")

        # Load angle data
        self.load_angle_data(angles_df)

        # Calculate velocities if not provided
        if velocity_df is None:
            fps = self._get_fps()
            self.velocity_df = self.biomechanics.calculate_velocity_series(self.angles_df, fps)
            logger.info(f"Calculated velocities for {len(self.velocity_df.columns)} joints")
        else:
            self.velocity_df = velocity_df
            logger.info(f"Using provided velocity data with {len(velocity_df.columns)} columns")

        # Prepare metadata
        analysis_metadata = {
            'timestamp': datetime.now().isoformat(),
            'video_name': video_name,
            'fps': self._get_fps(),
            'total_frames': len(self.angles_df),
            'duration_seconds': len(self.angles_df) / self._get_fps(),
            'enabled_frameworks': list(self.enabled_frameworks.keys()),
            'has_velocity_data': self.velocity_df is not None and not self.velocity_df.empty,
            **(metadata or {})
        }

        # Create output directory
        output_path = Path(output_dir)
        ensure_dir(output_path)

        # Run each framework
        self.results = {}
        framework_results = {}

        for fw_name, framework in self.enabled_frameworks.items():
            logger.info(f"\n📊 Running {fw_name} analysis...")

            try:
                # Validate data for this framework
                is_valid, missing = framework.validate_angles(self.angles_df)
                if not is_valid:
                    logger.warning(f"  ⚠️  {fw_name} missing required angles: {missing}")
                    logger.warning(f"  Skipping {fw_name} analysis")
                    continue

                # Check if framework needs velocity data
                needs_velocity = hasattr(framework, 'requires_velocity') and framework.requires_velocity

                # Run analysis with velocity data if available and needed
                fw_result = framework.analyze(
                    angles_df=self.angles_df,
                    velocity_df=self.velocity_df if (needs_velocity or fw_name == 'HIPE') else None,
                    metadata=analysis_metadata
                )

                # Store results
                framework_results[fw_name] = fw_result
                self.results[fw_name] = fw_result

                # Save framework-specific results
                self._save_framework_results(
                    fw_result,
                    output_path,
                    video_name,
                    fw_name.lower()
                )

                logger.info(f"  ✅ {fw_name} analysis complete")

            except Exception as e:
                logger.error(f"  ❌ {fw_name} analysis failed: {e}", exc_info=True)
                framework_results[fw_name] = {'error': str(e)}

        # Save combined results
        combined_results = {
            'metadata': analysis_metadata,
            'frameworks': framework_results
        }

        self._save_combined_results(combined_results, output_path, video_name)

        # Save core angle data
        self._save_core_data(output_path, video_name)

        # Log summary
        self._log_analysis_summary()

        return combined_results

    def _save_framework_results(self,
                                results: Dict,
                                output_path: Path,
                                video_name: str,
                                fw_name: str) -> None:
        """
        Save framework-specific results to JSON.

        Args:
            results: Framework results dictionary
            output_path: Output directory
            video_name: Base video name
            fw_name: Framework name (lowercase)
        """
        filename = output_path / f"{video_name}_{fw_name}_results.json"

        # Convert numpy types to Python native for JSON
        def convert_to_serializable(obj):
            if hasattr(obj, 'tolist'):  # numpy arrays
                return obj.tolist()
            if hasattr(obj, 'item'):  # numpy scalars
                return obj.item()
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            if pd.isna(obj):
                return None
            raise TypeError(f"Object of type {type(obj)} not serializable")

        with open(filename, 'w') as f:
            json.dump(results, f, default=convert_to_serializable, indent=2)

        logger.debug(f"  💾 Saved {fw_name} results to {filename}")

    def _save_combined_results(self,
                               results: Dict,
                               output_path: Path,
                               video_name: str) -> None:
        """
        Save combined results from all frameworks.

        Args:
            results: Combined results dictionary
            output_path: Output directory
            video_name: Base video name
        """
        filename = output_path / f"{video_name}_analysis_results.json"

        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"💾 Saved combined results to {filename}")

    def _save_core_data(self, output_path: Path, video_name: str) -> None:
        """
        Save core angle data.

        Args:
            output_path: Output directory
            video_name: Base video name
        """
        # Save angles CSV
        angles_file = output_path / f"{video_name}_angles.csv"
        self.angles_df.to_csv(angles_file, index=False)
        logger.debug(f"💾 Saved angle data to {angles_file}")

        # Save velocity CSV if available
        if self.velocity_df is not None:
            velocity_file = output_path / f"{video_name}_velocities.csv"
            self.velocity_df.to_csv(velocity_file, index=False)
            logger.debug(f"💾 Saved velocity data to {velocity_file}")

    def _log_analysis_summary(self) -> None:
        """Log a summary of the analysis results."""
        logger.info(f"\n{'=' * 60}")
        logger.info(f"📈 Analysis Complete - Summary")
        logger.info(f"{'=' * 60}")

        # List successful frameworks
        successful = [fw for fw in self.enabled_frameworks.keys() if fw in self.results]
        logger.info(f"✅ Successful frameworks: {', '.join(successful)}")

        # List failed frameworks
        failed = [fw for fw in self.enabled_frameworks.keys() if fw not in self.results]
        if failed:
            logger.warning(f"❌ Failed frameworks: {', '.join(failed)}")

        # HIPE-specific summary if available
        if 'HIPE' in self.results:
            hipe = self.results['HIPE']
            flags = hipe.get('action_levels', {})
            exceeded = [k for k, v in flags.items() if v]

            if exceeded:
                logger.warning(f"\n⚠️  HIPE Action Levels Exceeded:")
                for flag in exceeded:
                    logger.warning(f"  • {flag}")
            else:
                logger.info(f"\n✓ All HIPE action levels within limits")

        logger.info(f"{'=' * 60}")

    def get_results(self, framework: Optional[str] = None) -> Any:
        """
        Get results from analysis.

        Args:
            framework: Optional framework name to get specific results

        Returns:
            Results dictionary for specified framework or all results
        """
        if framework:
            return self.results.get(framework)
        return self.results

    def export_for_statistics(self, output_dir: str) -> None:
        """
        Export data in formats suitable for statistical analysis.

        Args:
            output_dir: Directory to save exports
        """
        export_dir = Path(output_dir) / 'research'
        ensure_dir(export_dir)

        for fw_name, results in self.results.items():
            if 'exports' in results:
                for export_name, data in results['exports'].items():
                    if data:
                        import pandas as pd
                        df = pd.DataFrame(data)
                        filename = export_dir / f"{fw_name.lower()}_{export_name}.csv"
                        df.to_csv(filename, index=False)
                        logger.debug(f"📊 Exported {filename}")

        logger.info(f"📊 Research exports saved to {export_dir}")