"""
Visualization module for AutoPostureCV.
Creates comprehensive plots and charts from ergonomic analysis results.

Version: 1.1.1
Last Updated: 2026-03-14
----------------------------------------------------------------------
CHANGES IN THIS VERSION (1.1.1):
- FIXED: Standardized key naming across all research plots
- FIXED: Now handles both 'arm_elevation' and 'trunk_flexion' dictionaries
- FIXED: Better error handling for missing data
- All original functionality preserved unchanged
----------------------------------------------------------------------
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path

from .utils import setup_logging

# ======================================================================
# Import research thresholds for consistency
# ======================================================================
try:
    from .constants import (
        ARM_ELEVATION_THRESHOLDS, TRUNK_FLEXION_THRESHOLDS,
        ARM_NEUTRAL_MAX, TRUNK_NEUTRAL_MAX,
        VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN, VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )
    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    # Define fallback values if constants not available
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    ARM_NEUTRAL_MAX = 20
    TRUNK_NEUTRAL_MAX = 20
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    VELOCITY_ACTION_MEDIAN = 30.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }

logger = setup_logging()


class ResultVisualizer:
    """
    Creates visualizations from ergonomic analysis results.

    Generates:
    - Percentile analysis plots
    - Time proportion charts
    - Movement speed analysis
    - Risk assessment visualizations
    - Joint time series plots
    - Exposure heatmaps
    - Posture classification charts
    - Combined summary plots

    NEW: Research-aligned visualizations:
    - Arm elevation time above thresholds
    - Trunk flexion time above thresholds
    - Velocity category distributions
    - Neutral recovery frequency charts
    - Action level flag indicators
    """

    def __init__(self, config: Dict):
        """
        Initialize the visualizer.

        Args:
            config: Configuration dictionary with visualization settings
        """
        self.config = config
        viz_config = config.get('visualization', {})

        self.style = viz_config.get('style', 'seaborn-v0_8-darkgrid')
        self.figure_size = viz_config.get('figure_size', [12, 8])
        self.dpi = viz_config.get('dpi', 100)
        self.colors = viz_config.get('colors', {
            'neutral': 'green',
            'moderate': 'yellow',
            'high': 'orange',
            'extreme': 'red',
            'very_high': 'darkred'
        })

        # Research-specific colors
        self.research_colors = {
            'arm_30': 'lightblue',
            'arm_60': 'orange',
            'arm_90': 'red',
            'trunk_30': 'lightgreen',
            'trunk_45': 'yellow',
            'trunk_60': 'orange',
            'trunk_90': 'red',
            'velocity_low': 'green',
            'velocity_medium': 'orange',
            'velocity_high': 'red',
            'exceeded': 'red',
            'acceptable': 'green'
        }

        plt.style.use(self.style)
        logger.info(f"ResultVisualizer initialized with style: {self.style}")

    def _safe_get_research_data(self, results: Dict, data_path: List[str], default=None):
        """
        Safely navigate nested dictionaries to get research data.

        Args:
            results: Results dictionary
            data_path: List of keys to navigate
            default: Default value if path not found

        Returns:
            Value at path or default
        """
        current = results
        for key in data_path:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    def plot_percentile_analysis(self, results: Dict, save_path: str = './figures',
                                 show: bool = False, dpi: int = 100,
                                 format: str = 'png') -> List[str]:
        """
        Create percentile analysis plots for all joints.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format (png, pdf, svg, jpg)

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        if 'time_series_stats' not in results:
            logger.warning("No time series stats found in results")
            return saved_files

        stats = results['time_series_stats']

        # Prepare data for plotting
        joints = []
        p10_values = []  # 10th percentile
        p50_values = []
        p90_values = []
        p95_values = []

        for joint, joint_stats in stats.items():
            joints.append(joint.replace('_', ' ').title())
            p10_values.append(joint_stats.get('p10', 0))
            p50_values.append(joint_stats.get('p50', 0))
            p90_values.append(joint_stats.get('p90', 0))
            p95_values.append(joint_stats.get('p95', 0))

        if not joints:
            return saved_files

        # Create plot
        fig, ax = plt.subplots(figsize=(12, max(6, len(joints) * 0.4)))
        x = np.arange(len(joints))
        width = 0.2

        ax.barh(x - 1.5*width, p10_values, width, label='P10',
                color='purple', alpha=0.7)
        ax.barh(x - 0.5*width, p50_values, width, label='P50 (Median)',
                color='blue', alpha=0.7)
        ax.barh(x + 0.5*width, p90_values, width, label='P90',
                color='orange', alpha=0.7)
        ax.barh(x + 1.5*width, p95_values, width, label='P95',
                color='red', alpha=0.7)

        ax.set_xlabel('Angle (degrees)')
        ax.set_title('Percentile Analysis by Joint')
        ax.set_yticks(x)
        ax.set_yticklabels(joints)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add threshold lines
        for thresh in [20, 30, 45, 60]:
            ax.axvline(x=thresh, color='gray', linestyle='--', alpha=0.5,
                       label=f'Threshold {thresh}°' if thresh == 20 else "")

        plt.tight_layout()

        # Save
        filename = f"percentile_analysis.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved percentile plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_time_proportions(self, results: Dict, save_path: str = './figures',
                              show: bool = False, dpi: int = 100,
                              format: str = 'png') -> List[str]:
        """
        Create time proportion analysis plots.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        if 'risk_summary' not in results:
            logger.warning("No risk summary found in results")
            return saved_files

        summary = results['risk_summary']

        # Extract time above thresholds
        data = []
        joints = []

        for joint, joint_summary in summary.items():
            if joint == 'overall':
                continue

            joint_name = joint.replace('_', ' ').title()
            joints.append(joint_name)

            row = {'Joint': joint_name}
            for thresh in [20, 30, 45, 60]:
                key = f'time_above_{thresh}'
                if key in joint_summary:
                    row[f'>{thresh}°'] = joint_summary[key] * 100
            data.append(row)

        if not data:
            return saved_files

        df = pd.DataFrame(data)
        df.set_index('Joint', inplace=True)

        # Create stacked bar chart
        fig, ax = plt.subplots(figsize=(12, 6))

        df.plot(kind='bar', stacked=True, ax=ax, colormap='YlOrRd')

        ax.set_xlabel('Joint')
        ax.set_ylabel('Percentage of Time (%)')
        ax.set_title('Time Spent Above Angle Thresholds')
        ax.legend(title='Threshold')
        ax.grid(True, alpha=0.3, axis='y')

        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        # Save
        filename = f"time_proportions.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved time proportions plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_movement_speeds(self, results: Dict, save_path: str = './figures',
                             show: bool = False, dpi: int = 100,
                             format: str = 'png') -> List[str]:
        """
        Create movement speed analysis plots.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        if 'movement_analysis' not in results:
            logger.warning("No movement analysis found in results")
            return saved_files

        movement = results['movement_analysis']

        if 'velocity_stats' not in movement:
            return saved_files

        # Prepare data
        joints = []
        mean_vel = []
        max_vel = []
        p95_vel = []

        for joint, stats in movement['velocity_stats'].items():
            joints.append(joint.replace('_', ' ').title())
            mean_vel.append(stats.get('mean_velocity', 0))
            max_vel.append(stats.get('max_velocity', 0))
            p95_vel.append(stats.get('p95_velocity', 0))

        if not joints:
            return saved_files

        # Create grouped bar chart
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(joints))
        width = 0.25

        ax.bar(x - width, mean_vel, width, label='Mean', color='blue', alpha=0.7)
        ax.bar(x, p95_vel, width, label='P95', color='orange', alpha=0.7)
        ax.bar(x + width, max_vel, width, label='Max', color='red', alpha=0.7)

        # Add action level line for median velocity
        ax.axhline(y=VELOCITY_ACTION_MEDIAN, color='red', linestyle='--',
                   alpha=0.7, label=f'Action Level ({VELOCITY_ACTION_MEDIAN}°/s)')

        ax.set_xlabel('Joint')
        ax.set_ylabel('Velocity (degrees/second)')
        ax.set_title('Movement Speeds by Joint')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save
        filename = f"movement_speeds.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved movement speeds plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    # ==================================================================
    # Research Metrics Visualization Methods
    # ==================================================================

    def plot_arm_elevation_exposure(self, results: Dict, save_path: str = './figures',
                                    show: bool = False, dpi: int = 100,
                                    format: str = 'png') -> List[str]:
        """
        Create arm elevation exposure plot (HIPE study compliance).

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        # Try to get research_analysis from different possible locations
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        if not research:
            logger.warning("No research analysis found in results")
            return saved_files

        # Try to get arm_elevation data (could be at different paths)
        arm_data = research.get('arm_elevation', {})

        # If arm_elevation is empty, try looking for it in other places
        if not arm_data:
            # Try to get from time_above or other sections
            time_above = research.get('time_above', {})
            for joint, data in time_above.items():
                if 'arm' in joint or 'shoulder' in joint or 'elbow' in joint:
                    # Convert to arm_elevation format
                    arm_data[joint] = data

        if not arm_data:
            logger.warning("No arm elevation data found")
            return saved_files

        # Prepare data
        joints = []
        time_30 = []
        time_60 = []
        time_90 = []

        for joint, thresholds in arm_data.items():
            joints.append(joint.replace('_', ' ').title())
            time_30.append(thresholds.get(30, 0))
            time_60.append(thresholds.get(60, 0))
            time_90.append(thresholds.get(90, 0))

        if not joints:
            return saved_files

        # Create grouped bar chart
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(joints))
        width = 0.25

        bars30 = ax.bar(x - width, time_30, width, label='>30°',
                        color=self.research_colors['arm_30'], alpha=0.7)
        bars60 = ax.bar(x, time_60, width, label='>60°',
                        color=self.research_colors['arm_60'], alpha=0.7)
        bars90 = ax.bar(x + width, time_90, width, label='>90°',
                        color=self.research_colors['arm_90'], alpha=0.7)

        # Add action level lines
        ax.axhline(y=ACTION_LEVELS['arm_30_exceed'], color='blue', linestyle='--',
                   alpha=0.5, label=f'Action Level 30° (>50%)')
        ax.axhline(y=ACTION_LEVELS['arm_60_exceed'], color='orange', linestyle='--',
                   alpha=0.5, label=f'Action Level 60° (>10%)')

        ax.set_xlabel('Joint')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('Arm Elevation Exposure - Time Above Thresholds')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # Highlight bars that exceed action levels
        for i, (j30, j60) in enumerate(zip(time_30, time_60)):
            if j30 > ACTION_LEVELS['arm_30_exceed']:
                bars30[i].set_edgecolor('red')
                bars30[i].set_linewidth(2)
            if j60 > ACTION_LEVELS['arm_60_exceed']:
                bars60[i].set_edgecolor('red')
                bars60[i].set_linewidth(2)

        plt.tight_layout()

        # Save
        filename = f"arm_elevation_exposure.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved arm elevation exposure plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_trunk_flexion_exposure(self, results: Dict, save_path: str = './figures',
                                    show: bool = False, dpi: int = 100,
                                    format: str = 'png') -> List[str]:
        """
        Create trunk flexion exposure plot (HIPE study compliance).

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        # Try to get research_analysis from different possible locations
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        if not research:
            logger.warning("No research analysis found in results")
            return saved_files

        # Try to get trunk_flexion data (could be at different paths)
        trunk_data = research.get('trunk_flexion', {})

        # If trunk_flexion is empty, try looking for it in other places
        if not trunk_data:
            # Try to get from time_above or other sections
            time_above = research.get('time_above', {})
            for joint, data in time_above.items():
                if 'trunk' in joint:
                    # Convert to trunk_flexion format
                    trunk_data[joint] = data

        if not trunk_data:
            logger.warning("No trunk flexion data found")
            return saved_files

        # Prepare data
        joints = []
        time_30 = []
        time_45 = []
        time_60 = []
        time_90 = []

        for joint, thresholds in trunk_data.items():
            joints.append(joint.replace('_', ' ').title())
            time_30.append(thresholds.get(30, 0))
            time_45.append(thresholds.get(45, 0))
            time_60.append(thresholds.get(60, 0))
            time_90.append(thresholds.get(90, 0))

        if not joints:
            return saved_files

        # Create grouped bar chart
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(joints))
        width = 0.2

        bars30 = ax.bar(x - 1.5*width, time_30, width, label='>30°',
                        color=self.research_colors['trunk_30'], alpha=0.7)
        bars45 = ax.bar(x - 0.5*width, time_45, width, label='>45°',
                        color=self.research_colors['trunk_45'], alpha=0.7)
        bars60 = ax.bar(x + 0.5*width, time_60, width, label='>60°',
                        color=self.research_colors['trunk_60'], alpha=0.7)
        bars90 = ax.bar(x + 1.5*width, time_90, width, label='>90°',
                        color=self.research_colors['trunk_90'], alpha=0.7)

        # Add action level line for 45°
        ax.axhline(y=ACTION_LEVELS['trunk_45_exceed'], color='red', linestyle='--',
                   alpha=0.5, label=f'Action Level 45° (>12.5%)')

        ax.set_xlabel('Joint')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('Trunk Flexion Exposure - Time Above Thresholds')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # Highlight bars that exceed action level
        for i, t45 in enumerate(time_45):
            if t45 > ACTION_LEVELS['trunk_45_exceed']:
                bars45[i].set_edgecolor('red')
                bars45[i].set_linewidth(2)

        plt.tight_layout()

        # Save
        filename = f"trunk_flexion_exposure.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved trunk flexion exposure plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_velocity_categories(self, results: Dict, save_path: str = './figures',
                                 show: bool = False, dpi: int = 100,
                                 format: str = 'png') -> List[str]:
        """
        Create velocity category distribution plot.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        # Try to get research_analysis from different possible locations
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        if not research:
            logger.warning("No research analysis found in results")
            return saved_files

        # Try to get velocity_metrics data
        velocity_data = research.get('velocity_metrics', {})

        # If velocity_metrics is empty, try looking for it in other places
        if not velocity_data:
            # Try to get from movement_analysis
            movement = results.get('movement_analysis', {})
            velocity_stats = movement.get('velocity_stats', {})
            if velocity_stats:
                # Convert to velocity_metrics format
                for joint, stats in velocity_stats.items():
                    if 'risk_classification' in stats:
                        risk = stats['risk_classification']
                        velocity_data[joint] = {
                            'low': risk.get('time_slow', 0) * 100,
                            'medium': risk.get('time_moderate', 0) * 100,
                            'high': risk.get('time_fast', 0) * 100
                        }

        if not velocity_data:
            logger.warning("No velocity metrics found")
            return saved_files

        # Prepare data for stacked bar chart
        joints = []
        low_pct = []
        medium_pct = []
        high_pct = []

        for joint, categories in velocity_data.items():
            joints.append(joint.replace('_', ' ').title())
            low_pct.append(categories.get('low', 0))
            medium_pct.append(categories.get('medium', 0))
            high_pct.append(categories.get('high', 0))

        if not joints:
            return saved_files

        # Create stacked bar chart
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(joints))
        width = 0.6

        p1 = ax.bar(x, low_pct, width, label='Low Velocity',
                    color=self.research_colors['velocity_low'], alpha=0.7)
        p2 = ax.bar(x, medium_pct, width, bottom=low_pct, label='Medium Velocity',
                    color=self.research_colors['velocity_medium'], alpha=0.7)
        p3 = ax.bar(x, high_pct, width, bottom=np.array(low_pct) + np.array(medium_pct),
                    label='High Velocity', color=self.research_colors['velocity_high'], alpha=0.7)

        ax.set_xlabel('Joint')
        ax.set_ylabel('Percentage of Time (%)')
        ax.set_title(f'Movement Velocity Categories\n(Low: <{VELOCITY_LOW_MAX}°/s, High: >{VELOCITY_HIGH_MIN}°/s)')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # Add median velocity indicators if available
        median_velocities = research.get('median_velocities', {})
        for i, joint in enumerate(joints):
            joint_key = joint.lower().replace(' ', '_')
            if joint_key in median_velocities:
                med_vel = median_velocities[joint_key]
                if med_vel > VELOCITY_ACTION_MEDIAN:
                    ax.text(i, 102, '⚠️', ha='center', va='bottom', color='red', fontsize=12)

        plt.tight_layout()

        # Save
        filename = f"velocity_categories.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved velocity categories plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_recovery_metrics(self, results: Dict, save_path: str = './figures',
                              show: bool = False, dpi: int = 100,
                              format: str = 'png') -> List[str]:
        """
        Create neutral recovery metrics plot.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        # Try to get research_analysis from different possible locations
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        if not research:
            logger.warning("No research analysis found in results")
            return saved_files

        # Try to get recovery_metrics data
        recovery_data = research.get('recovery_metrics', {})

        if not recovery_data:
            logger.warning("No recovery metrics found")
            return saved_files

        # Prepare data
        joints = []
        frequencies = []
        total_times = []

        for joint, recovery in recovery_data.items():
            joints.append(joint.replace('_', ' ').title())
            frequencies.append(recovery.get('frequency_per_minute', 0))
            total_times.append(recovery.get('total_recovery_time', 0))

        if not joints:
            return saved_files

        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Frequency bar chart
        bars1 = ax1.bar(joints, frequencies, color='skyblue', alpha=0.7)
        ax1.set_xlabel('Joint')
        ax1.set_ylabel('Recovery Periods per Minute')
        ax1.set_title('Neutral Posture Recovery Frequency')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, freq in zip(bars1, frequencies):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{freq:.2f}', ha='center', va='bottom')

        # Total time bar chart
        bars2 = ax2.bar(joints, total_times, color='lightgreen', alpha=0.7)
        ax2.set_xlabel('Joint')
        ax2.set_ylabel('Total Recovery Time (seconds)')
        ax2.set_title('Total Time in Neutral Posture')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, time_val in zip(bars2, total_times):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{time_val:.1f}s', ha='center', va='bottom')

        plt.suptitle(f'Neutral Posture Recovery Analysis\n(Neutral <{ARM_NEUTRAL_MAX}° for >3s)',
                     fontsize=14)
        plt.tight_layout()

        # Save
        filename = f"recovery_metrics.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved recovery metrics plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_action_level_flags(self, results: Dict, save_path: str = './figures',
                                show: bool = False, dpi: int = 100,
                                format: str = 'png') -> List[str]:
        """
        Create action level flags visualization.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        # Try to get research_analysis from different possible locations
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        if not research:
            logger.warning("No research analysis found in results")
            return saved_files

        # Try to get action_level_flags from different possible locations
        flags = research.get('action_level_flags', {})

        # If not in research_analysis, try metadata
        if not flags:
            metadata = results.get('metadata', {})
            flags = metadata.get('action_levels_exceeded', {})

        if not flags:
            logger.warning("No action level flags found")
            return saved_files

        # Prepare data
        flag_names = []
        flag_values = []
        flag_colors = []

        flag_descriptions = {
            'arm_30_exceeded': 'Arm >30°',
            'arm_60_exceeded': 'Arm >60°',
            'arm_velocity_exceeded': 'Arm Velocity',
            'trunk_45_exceeded': 'Trunk >45°'
        }

        for flag, exceeded in flags.items():
            if flag in flag_descriptions:
                flag_names.append(flag_descriptions[flag])
                flag_values.append(1 if exceeded else 0)
                flag_colors.append(self.research_colors['exceeded'] if exceeded
                                   else self.research_colors['acceptable'])

        if not flag_names:
            return saved_files

        # Create horizontal bar chart
        fig, ax = plt.subplots(figsize=(10, 5))

        y_pos = np.arange(len(flag_names))
        bars = ax.barh(y_pos, flag_values, color=flag_colors, alpha=0.7)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(flag_names)
        ax.set_xlabel('Status')
        ax.set_title('Research Action Level Exceedances')
        ax.set_xlim([0, 1.2])

        # Add labels
        for i, (bar, exceeded) in enumerate(zip(bars, flag_values)):
            if exceeded:
                ax.text(1.05, i, '⚠️ EXCEEDED', va='center', color='red', fontweight='bold')
            else:
                ax.text(1.05, i, '✓ Within Limits', va='center', color='green')

        # Add vertical line at 1
        ax.axvline(x=1, color='gray', linestyle='--', alpha=0.5)

        plt.tight_layout()

        # Save
        filename = f"action_level_flags.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved action level flags plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_risk_assessment(self, results: Dict, save_path: str = './figures',
                             show: bool = False, dpi: int = 100,
                             format: str = 'png') -> List[str]:
        """
        Create risk assessment summary plot.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))  # Changed to 2x3 to accommodate research metrics

        # RULA scores
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            scores = rula.get('scores', [])
            if scores:
                axes[0, 0].hist(scores, bins=7, range=(1, 8),
                                color='skyblue', edgecolor='black', alpha=0.7)
                axes[0, 0].set_xlabel('RULA Score')
                axes[0, 0].set_ylabel('Frequency')
                axes[0, 0].set_title(f'RULA Score Distribution\nMean: {rula.get("mean_score", 0):.2f}')
                axes[0, 0].grid(True, alpha=0.3)

        # REBA scores
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            scores = reba.get('scores', [])
            if scores:
                axes[0, 1].hist(scores, bins=15, range=(1, 16),
                                color='lightgreen', edgecolor='black', alpha=0.7)
                axes[0, 1].set_xlabel('REBA Score')
                axes[0, 1].set_ylabel('Frequency')
                axes[0, 1].set_title(f'REBA Score Distribution\nMean: {reba.get("mean_score", 0):.2f}')
                axes[0, 1].grid(True, alpha=0.3)

        # RAMP scores
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            scores = ramp.get('scores', [])
            if scores:
                axes[0, 2].hist(scores, bins=5, range=(1, 6),
                                color='salmon', edgecolor='black', alpha=0.7)
                axes[0, 2].set_xlabel('RAMP Score')
                axes[0, 2].set_ylabel('Frequency')
                axes[0, 2].set_title(f'RAMP Score Distribution\nMean: {ramp.get("mean_score", 0):.2f}')
                axes[0, 2].grid(True, alpha=0.3)

        # Action level flags (bottom left)
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        flags = research.get('action_level_flags', {})

        if flags:
            flag_names = []
            flag_status = []

            flag_descriptions = {
                'arm_30_exceeded': 'Arm >30°',
                'arm_60_exceeded': 'Arm >60°',
                'arm_velocity_exceeded': 'Arm Velocity',
                'trunk_45_exceeded': 'Trunk >45°'
            }

            for flag, exceeded in flags.items():
                if flag in flag_descriptions:
                    flag_names.append(flag_descriptions[flag])
                    flag_status.append('Exceeded' if exceeded else 'OK')

            if flag_names:
                y_pos = np.arange(len(flag_names))
                colors_flag = ['red' if s == 'Exceeded' else 'green' for s in flag_status]
                axes[1, 0].barh(y_pos, [1] * len(flag_names), color=colors_flag, alpha=0.7)
                axes[1, 0].set_yticks(y_pos)
                axes[1, 0].set_yticklabels(flag_names)
                axes[1, 0].set_xlim([0, 1.5])
                axes[1, 0].set_xticks([])
                axes[1, 0].set_title('Action Level Flags')
                for i, status in enumerate(flag_status):
                    axes[1, 0].text(1.1, i, status, va='center',
                                    color='red' if status == 'Exceeded' else 'green')

        # Overall risk (bottom middle)
        if 'overall_risk_score' in results:
            risk = results['overall_risk_score']
            colors_risk = ['green' if risk < 0.2 else 'yellow' if risk < 0.4
                          else 'orange' if risk < 0.6 else 'red']

            axes[1, 1].bar(['Overall Risk'], [risk], color=colors_risk)
            axes[1, 1].set_ylim([0, 1])
            axes[1, 1].set_ylabel('Risk Score (0-1)')
            axes[1, 1].set_title(f'Overall Risk Score: {risk:.3f}')
            axes[1, 1].grid(True, alpha=0.3, axis='y')

            # Add threshold lines
            for thresh, color in [(0.2, 'green'), (0.4, 'orange'), (0.6, 'red')]:
                axes[1, 1].axhline(y=thresh, color=color, linestyle='--', alpha=0.5)

        # Recovery metrics summary (bottom right)
        recovery_data = research.get('recovery_metrics', {})
        if recovery_data:
            joints_rec = list(recovery_data.keys())[:3]  # Top 3 joints
            freqs = [recovery_data[j].get('frequency_per_minute', 0) for j in joints_rec]

            axes[1, 2].bar([j.replace('_', ' ').title() for j in joints_rec], freqs,
                           color='lightblue', alpha=0.7)
            axes[1, 2].set_xlabel('Joint')
            axes[1, 2].set_ylabel('Recovery Periods/min')
            axes[1, 2].set_title('Neutral Recovery Frequency')
            axes[1, 2].tick_params(axis='x', rotation=45)

        plt.tight_layout()

        # Save
        filename = f"risk_assessment.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved risk assessment plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_joint_timeseries(self, angles_df: pd.DataFrame,
                              joints: Optional[List[str]] = None,
                              save_path: str = './figures',
                              show: bool = False, dpi: int = 100,
                              format: str = 'png') -> List[str]:
        """
        Create time series plots for specified joints.

        Args:
            angles_df: DataFrame with angle time series
            joints: List of joints to plot (None for all)
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        if angles_df.empty:
            logger.warning("Empty angle DataFrame provided")
            return saved_files

        # Get angle columns
        angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

        if joints:
            angle_cols = [col for col in angle_cols
                          if any(j in col for j in joints)]

        if not angle_cols:
            logger.warning("No matching joint columns found")
            return saved_files

        # Create time array
        if 'timestamp' in angles_df.columns:
            time = angles_df['timestamp'].values
            time_label = 'Time (seconds)'
        else:
            time = np.arange(len(angles_df))
            time_label = 'Frame'

        # Create subplots
        n_cols = 2
        n_rows = (len(angle_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

        for i, col in enumerate(angle_cols):
            if i < len(axes):
                joint_name = col.replace('_angle', '').replace('_', ' ').title()
                axes[i].plot(time, angles_df[col].values, linewidth=1)
                axes[i].set_xlabel(time_label)
                axes[i].set_ylabel('Angle (degrees)')
                axes[i].set_title(joint_name)
                axes[i].grid(True, alpha=0.3)

                # Add threshold lines with research-aligned colors
                for thresh, color, style in [(20, 'green', '--'),
                                             (30, 'orange', '--'),
                                             (45, 'red', '--'),
                                             (60, 'darkred', '--')]:
                    axes[i].axhline(y=thresh, color=color, linestyle=style, alpha=0.3,
                                   label=f'{thresh}°' if i == 0 else "")

        # Hide unused subplots
        for i in range(len(angle_cols), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        # Save
        filename = f"joint_timeseries.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved joint timeseries plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_exposure_heatmap(self, results: Dict, save_path: str = './figures',
                              show: bool = False, dpi: int = 100,
                              format: str = 'png') -> List[str]:
        """
        Create exposure analysis heatmap.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        if 'exposure_analysis' not in results:
            logger.warning("No exposure analysis found in results")
            return saved_files

        exposure = results['exposure_analysis']

        # Prepare data matrix
        joints = []
        thresholds = ['>20deg', '>30deg', '>45deg', '>60deg']
        data = []

        for joint, joint_data in exposure.items():
            joints.append(joint.replace('_', ' ').title())
            row = []
            for thresh in thresholds:
                if thresh in joint_data:
                    row.append(joint_data[thresh].get('exposure_index', 0))
                else:
                    row.append(0)
            data.append(row)

        if not data:
            return saved_files

        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, max(6, len(joints) * 0.5)))

        im = ax.imshow(data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

        # Add labels
        ax.set_xticks(np.arange(len(thresholds)))
        ax.set_yticks(np.arange(len(joints)))
        ax.set_xticklabels([t.replace('>', '').replace('deg', '°') for t in thresholds])
        ax.set_yticklabels(joints)

        # Add colorbar
        plt.colorbar(im, ax=ax, label='Exposure Index')

        # Add text annotations
        for i in range(len(joints)):
            for j in range(len(thresholds)):
                text = ax.text(j, i, f'{data[i][j]:.2f}',
                               ha="center", va="center",
                               color="white" if data[i][j] > 0.5 else "black")

        ax.set_xlabel('Threshold')
        ax.set_ylabel('Joint')
        ax.set_title('Exposure Analysis Heatmap')

        plt.tight_layout()

        # Save
        filename = f"exposure_heatmap.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved exposure heatmap to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def plot_posture_classification(self, results: Dict,
                                    save_path: str = './figures',
                                    show: bool = False, dpi: int = 100,
                                    format: str = 'png') -> List[str]:
        """
        Create posture classification pie chart.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        if 'posture_classification' not in results:
            logger.warning("No posture classification found in results")
            return saved_files

        posture = results['posture_classification']

        # Prepare data
        labels = []
        sizes = []
        colors_list = []

        for category, data in posture.items():
            if isinstance(data, dict) and 'percentage' in data:
                labels.append(category.title())
                sizes.append(data['percentage'])
                colors_list.append(self.colors.get(category, 'gray'))

        if not sizes:
            return saved_files

        # Create pie chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Pie chart
        wedges, texts, autotexts = ax1.pie(sizes, labels=labels, colors=colors_list,
                                           autopct='%1.1f%%', startangle=90)
        ax1.set_title('Posture Classification Distribution')

        # Bar chart
        bars = ax2.bar(labels, sizes, color=colors_list)
        ax2.set_xlabel('Posture Category')
        ax2.set_ylabel('Percentage of Time (%)')
        ax2.set_title('Posture Classification by Category')
        ax2.set_ylim([0, 100])

        # Add value labels on bars
        for bar, size in zip(bars, sizes):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{size:.1f}%', ha='center', va='bottom')

        plt.tight_layout()

        # Save
        filename = f"posture_classification.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved posture classification plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    def create_summary_plots(self, results: Dict, save_path: str = './figures',
                             show: bool = False, dpi: int = 100,
                             format: str = 'png') -> List[str]:
        """
        Create a comprehensive summary figure with multiple plots.

        Args:
            results: Analysis results dictionary
            save_path: Directory to save plots
            show: Whether to display plots
            dpi: Resolution for saved plots
            format: Output format

        Returns:
            List of saved file paths
        """
        os.makedirs(save_path, exist_ok=True)
        saved_files = []

        # Use constrained_layout instead of tight_layout
        fig = plt.figure(figsize=(20, 16), constrained_layout=True)

        # Create grid for subplots with constrained_layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

        # 1. Overall risk gauge (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        if 'overall_risk_score' in results:
            risk = results['overall_risk_score']
            colors_gauge = ['green', 'yellow', 'orange', 'red']
            ax1.barh(['Risk'], [risk], color=colors_gauge[min(int(risk * 4), 3)])
            ax1.set_xlim([0, 1])
            ax1.set_xlabel('Risk Score')
            ax1.set_title(f'Overall Risk: {risk:.3f}')
            ax1.grid(True, alpha=0.3)

        # 2. RULA distribution (top middle)
        ax2 = fig.add_subplot(gs[0, 1])
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            scores = rula.get('scores', [])
            if scores:
                ax2.hist(scores, bins=7, range=(1, 8), color='skyblue', edgecolor='black')
                ax2.set_xlabel('RULA Score')
                ax2.set_ylabel('Frequency')
                ax2.set_title(f'RULA (Mean: {rula.get("mean_score", 0):.2f})')

        # 3. REBA distribution (top right)
        ax3 = fig.add_subplot(gs[0, 2])
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            scores = reba.get('scores', [])
            if scores:
                ax3.hist(scores, bins=15, range=(1, 16), color='lightgreen', edgecolor='black')
                ax3.set_xlabel('REBA Score')
                ax3.set_ylabel('Frequency')
                ax3.set_title(f'REBA (Mean: {reba.get("mean_score", 0):.2f})')

        # 4. RAMP distribution (top rightmost)
        ax4 = fig.add_subplot(gs[0, 3])
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            if 'time_by_risk_level' in ramp:
                time_by_risk = ramp['time_by_risk_level']
                labels = ['Accept', 'Low', 'Med', 'High', 'V.High']
                values = [time_by_risk.get('acceptable', 0) * 100,
                          time_by_risk.get('low_risk', 0) * 100,
                          time_by_risk.get('medium_risk', 0) * 100,
                          time_by_risk.get('high_risk', 0) * 100,
                          time_by_risk.get('very_high_risk', 0) * 100]

                colors_ramp = ['green', 'yellow', 'orange', 'red', 'darkred']
                ax4.bar(labels, values, color=colors_ramp)
                ax4.set_ylabel('Time (%)')
                ax4.set_title('RAMP Distribution')
                ax4.tick_params(axis='x', rotation=45)

        # 5. Arm elevation exposure (second row, left)
        ax5 = fig.add_subplot(gs[1, 0])
        research = self._safe_get_research_data(results, ['research_analysis'], {})
        arm_data = research.get('arm_elevation', {})

        if arm_data:
            joints_arm = []
            time_60 = []
            for j, t in arm_data.items():
                joints_arm.append(j.replace('_', ' ').title()[:10])
                time_60.append(t.get(60, 0))

            if joints_arm:
                bars = ax5.bar(joints_arm, time_60, color='orange', alpha=0.7)
                ax5.axhline(y=ACTION_LEVELS['arm_60_exceed'], color='red',
                           linestyle='--', label='Action Level')
                ax5.set_ylabel('Time >60° (%)')
                ax5.set_title('Arm Elevation >60°')
                ax5.tick_params(axis='x', rotation=45)

        # 6. Trunk flexion exposure (second row, middle)
        ax6 = fig.add_subplot(gs[1, 1])
        trunk_data = research.get('trunk_flexion', {})

        if trunk_data:
            joints_trunk = []
            time_45 = []
            for j, t in trunk_data.items():
                joints_trunk.append(j.replace('_', ' ').title()[:10])
                time_45.append(t.get(45, 0))

            if joints_trunk:
                bars = ax6.bar(joints_trunk, time_45, color='red', alpha=0.7)
                ax6.axhline(y=ACTION_LEVELS['trunk_45_exceed'], color='darkred',
                           linestyle='--', label='Action Level')
                ax6.set_ylabel('Time >45° (%)')
                ax6.set_title('Trunk Flexion >45°')
                ax6.tick_params(axis='x', rotation=45)

        # 7. Velocity categories (second row, right)
        ax7 = fig.add_subplot(gs[1, 2:])
        velocity_data = research.get('velocity_metrics', {})

        if velocity_data:
            joints_vel = []
            high_pct = []
            for j, v in list(velocity_data.items())[:5]:  # Top 5 joints
                joints_vel.append(j.replace('_', ' ').title()[:10])
                high_pct.append(v.get('high', 0))

            if joints_vel:
                ax7.bar(joints_vel, high_pct, color='red', alpha=0.7)
                ax7.set_ylabel('Time High Velocity (%)')
                ax7.set_title(f'High Velocity Movements (>{VELOCITY_HIGH_MIN}°/s)')
                ax7.tick_params(axis='x', rotation=45)

        # 8. Posture classification (third row, left)
        ax8 = fig.add_subplot(gs[2, 0])
        if 'posture_classification' in results:
            posture = results['posture_classification']
            categories = []
            percentages = []
            colors_list = []
            for cat, data in posture.items():
                if isinstance(data, dict) and 'percentage' in data:
                    categories.append(cat.title())
                    percentages.append(data['percentage'])
                    colors_list.append(self.colors.get(cat, 'gray'))
            if categories:
                ax8.pie(percentages, labels=categories, colors=colors_list,
                        autopct='%1.1f%%', startangle=90)
                ax8.set_title('Posture Classification')

        # 9. Top 5 joints by P95 angle (third row, middle)
        ax9 = fig.add_subplot(gs[2, 1])
        if 'risk_summary' in results:
            joints_data = []
            for joint, summary in results['risk_summary'].items():
                if joint != 'overall' and 'p95_angle' in summary:
                    joints_data.append((joint.replace('_', ' ').title()[:10],
                                        summary['p95_angle']))

            if joints_data:
                joints_data.sort(key=lambda x: x[1], reverse=True)
                top_joints = joints_data[:5]
                joints_top = [j[0] for j in top_joints]
                angles_top = [j[1] for j in top_joints]

                colors_bar = ['red' if a > 60 else 'orange' if a > 45
                else 'yellow' if a > 20 else 'green' for a in angles_top]

                y_pos = np.arange(len(joints_top))
                ax9.barh(y_pos, angles_top, color=colors_bar)
                ax9.set_yticks(y_pos)
                ax9.set_yticklabels(joints_top)
                ax9.set_xlabel('P95 Angle (degrees)')
                ax9.set_title('Top 5 Joints by P95 Angle')
                ax9.axvline(x=45, color='red', linestyle='--', alpha=0.5)
                ax9.axvline(x=20, color='orange', linestyle='--', alpha=0.5)

        # 10. Recovery metrics (third row, right)
        ax10 = fig.add_subplot(gs[2, 2:])
        recovery_data = research.get('recovery_metrics', {})

        if recovery_data:
            joints_rec = list(recovery_data.keys())[:4]  # Top 4 joints
            freqs = [recovery_data[j].get('frequency_per_minute', 0) for j in joints_rec]

            ax10.bar([j.replace('_', ' ').title()[:10] for j in joints_rec], freqs,
                    color='lightblue', alpha=0.7)
            ax10.set_ylabel('Recovery Periods/min')
            ax10.set_title('Neutral Recovery Frequency')
            ax10.tick_params(axis='x', rotation=45)

        # 11. Movement speeds (bottom row, left)
        ax11 = fig.add_subplot(gs[3, 0])
        if 'movement_analysis' in results and 'velocity_stats' in results['movement_analysis']:
            movement = results['movement_analysis']
            joints_vel = []
            mean_vels = []
            for joint, stats in list(movement['velocity_stats'].items())[:4]:
                joints_vel.append(joint.replace('_', ' ').title()[:10])
                mean_vels.append(stats.get('mean_velocity', 0))

            if joints_vel:
                ax11.bar(joints_vel, mean_vels, color='purple', alpha=0.7)
                ax11.axhline(y=VELOCITY_ACTION_MEDIAN, color='red', linestyle='--')
                ax11.set_ylabel('Mean Velocity (°/s)')
                ax11.set_title('Movement Speeds')
                ax11.tick_params(axis='x', rotation=45)

        # 12. Recommendations summary (bottom row, middle)
        ax12 = fig.add_subplot(gs[3, 1:3])
        if 'recommendations' in results:
            recs = results['recommendations'][:4]
            y_pos = np.arange(len(recs))
            ax12.barh(y_pos, [1] * len(recs), color='lightblue')
            ax12.set_yticks(y_pos)
            ax12.set_yticklabels([f"Rec {i+1}" for i in range(len(recs))])
            ax12.set_xlim([0, 1])
            ax12.set_xticks([])
            ax12.set_title('Top Recommendations')
            for i, rec in enumerate(recs[:4]):
                ax12.text(0.5, i, rec[:40] + '...', ha='center', va='center',
                         fontsize=8, wrap=True)

        # 13. Metadata (bottom row, right)
        ax13 = fig.add_subplot(gs[3, 3])
        ax13.axis('off')
        if 'metadata' in results:
            meta = results['metadata']
            text = f"Analysis Summary\n"
            text += f"Frames: {meta.get('num_frames', 0)}\n"
            text += f"Duration: {meta.get('duration_seconds', 0):.1f}s\n"
            text += f"Joints: {len(meta.get('analyzed_joints', []))}\n"

            # Add action level summary
            flags = research.get('action_level_flags', {})
            exceeded = [k for k, v in flags.items() if v]
            if exceeded:
                text += f"\n⚠️ {len(exceeded)} action levels exceeded\n"
            else:
                text += f"\n✓ All action levels OK\n"

            ax13.text(0.1, 0.9, text, transform=ax13.transAxes,
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('Ergonomic Analysis Summary - Including Research Metrics', fontsize=16, y=0.98)

        # Save
        filename = f"complete_summary.{format}"
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=dpi, bbox_inches='tight')
        saved_files.append(filepath)
        logger.info(f"Saved complete summary plot to {filepath}")

        if show:
            plt.show()
        else:
            plt.close()

        return saved_files

    # new addition
    def create_annotated_video(self, video_path: str, angles_df: pd.DataFrame,
                               output_path: str, fps: int = 30):
        """
        Create annotated video with pose overlay and angle information.

        Args:
            video_path: Path to original video
            angles_df: DataFrame with angle data
            output_path: Path for output video
            fps: Frames per second for output video
        """
        try:
            # import cv2

            logger.info(f"Creating annotated video: {output_path}")

            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"Could not open video: {video_path}")
                return

            # Get video properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            original_fps = cap.get(cv2.CAP_PROP_FPS)

            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, min(fps, original_fps), (width, height))

            frame_idx = 0
            total_frames = min(len(angles_df), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

            while cap.isOpened() and frame_idx < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                # Add annotations
                if frame_idx < len(angles_df):
                    # Get angles for this frame
                    frame_angles = {}
                    for col in angles_df.columns:
                        if col.endswith('_angle'):
                            joint = col.replace('_angle', '')
                            if pd.notna(angles_df.iloc[frame_idx][col]):
                                frame_angles[joint] = angles_df.iloc[frame_idx][col]

                    # Draw overlay
                    frame = self._draw_angle_overlay(frame, frame_angles, frame_idx)

                out.write(frame)
                frame_idx += 1

                if frame_idx % 100 == 0:
                    logger.debug(f"Processed {frame_idx}/{total_frames} frames for annotation")

            cap.release()
            out.release()
            cv2.destroyAllWindows()

            logger.info(f"Annotated video saved to {output_path}")

        except ImportError:
            logger.error("OpenCV (cv2) not installed. Cannot create annotated video.")
        except Exception as e:
            logger.error(f"Failed to create annotated video: {e}")

    def _draw_angle_overlay(self, frame: np.ndarray, angles: Dict[str, float],
                            frame_idx: int) -> np.ndarray:
        """
        Draw angle overlay on frame.

        Args:
            frame: Video frame
            angles: Dictionary of joint angles
            frame_idx: Current frame index

        Returns:
            Annotated frame
        """
        # import cv2

        # Create semi-transparent overlay
        overlay = frame.copy()
        height, width = frame.shape[:2]

        # Draw background panel
        cv2.rectangle(overlay, (10, 10), (350, 250), (0, 0, 0), -1)

        # Add frame number
        cv2.putText(overlay, f"Frame: {frame_idx}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Add key angles with research-aligned color coding
        y_pos = 65
        key_joints = ['neck', 'trunk', 'left_elbow', 'right_elbow',
                      'left_knee', 'right_knee']

        for joint in key_joints:
            if joint in angles:
                angle = angles[joint]

                # Color code based on research thresholds
                if joint in ['neck', 'trunk']:
                    if angle < 20:
                        color = (0, 255, 0)  # Green
                    elif angle < 45:
                        color = (0, 255, 255)  # Yellow
                    elif angle < 60:
                        color = (0, 165, 255)  # Orange
                    else:
                        color = (0, 0, 255)  # Red
                else:  # arms and legs
                    if angle < 20:
                        color = (0, 255, 0)  # Green
                    elif angle < 45:
                        color = (0, 255, 255)  # Yellow
                    elif angle < 90:
                        color = (0, 165, 255)  # Orange
                    else:
                        color = (0, 0, 255)  # Red

                cv2.putText(overlay, f"{joint.replace('_', ' ').title()}: {angle:.1f}°",
                            (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                y_pos += 25

        # Blend overlay
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        return frame