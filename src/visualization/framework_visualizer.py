# src/visualization/framework_visualizer.py
"""
Framework-Aware Visualization Engine
=====================================

Generates visualizations based on enabled frameworks. Each framework
can register its own visualization types, and the engine ensures only
relevant plots are generated.

Features:
    - Framework-specific plot generation
    - Shared visualizations (time series, percentiles)
    - Combined summaries for multiple frameworks
    - Publication-quality output (high DPI, multiple formats)
"""

from typing import Dict, List, Optional, Any, Tuple
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
import logging
import numpy as np
import pandas as pd
from datetime import datetime

from src.utils import ensure_dir
from src.constants import (
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ACTION_LEVELS
)

# Setup module logger
logger = logging.getLogger(__name__)


class FrameworkVisualizer:
    """
    Generates visualizations for enabled frameworks.

    This class orchestrates the creation of all plots, ensuring that
    only visualizations for enabled frameworks are generated. It also
    handles shared visualizations (like time series) that are useful
    regardless of framework selection.

    Example:
        >>> visualizer = FrameworkVisualizer('output/figures')
        >>> visualizer.generate_all(results, enabled_frameworks, angles_df)
    """

    def __init__(self, output_dir: str, dpi: int = 300, fmt: str = 'png'):
        """
        Initialize the visualizer.

        Args:
            output_dir: Directory to save figures
            dpi: Resolution for saved figures
            fmt: Output format ('png', 'pdf', 'svg', 'jpg')
        """
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)
        self.dpi = dpi
        self.fmt = fmt
        self.generated_files = []

        # Set style for publication-quality plots
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
        plt.rcParams['figure.titlesize'] = 16

        # Color schemes for different frameworks
        self.colors = {
            'HIPE': {
                'primary': '#3498db',
                'secondary': '#e67e22',
                'tertiary': '#c0392b',
                'low': '#2ecc71',
                'medium': '#f39c12',
                'high': '#c0392b'
            },
            'WERGONOMICS': {
                'green': '#27ae60',
                'yellow': '#f39c12',
                'orange': '#e67e22',
                'red': '#c0392b',
                'compliant': '#27ae60',
                'non_compliant': '#c0392b'
            },
            'RULA': {
                'acceptable': '#27ae60',
                'investigate': '#f39c12',
                'immediate': '#c0392b'
            },
            'REBA': {
                'negligible': '#27ae60',
                'low': '#2ecc71',
                'medium': '#f39c12',
                'high': '#e67e22',
                'very_high': '#c0392b'
            },
            'RAMP': {
                'level1': '#27ae60',
                'level2': '#f1c40f',
                'level3': '#f39c12',
                'level4': '#e67e22',
                'level5': '#c0392b'
            }
        }

        logger.info(f"🎨 FrameworkVisualizer initialized (output: {output_dir}, format: {fmt})")

    def generate_all(self,
                     results: Dict[str, Any],
                     enabled_frameworks: List[str],
                     angles_df: Optional[pd.DataFrame] = None) -> List[str]:
        """
        Generate all visualizations for enabled frameworks.

        Args:
            results: Combined results from orchestrator (contains 'frameworks' key)
            enabled_frameworks: List of enabled framework names
            angles_df: Optional angle data for time series

        Returns:
            List of generated file paths
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"🎨 Generating visualizations for: {', '.join(enabled_frameworks)}")
        logger.info(f"{'=' * 60}")

        self.generated_files = []

        # Generate shared visualizations (always)
        if angles_df is not None:
            self._generate_timeseries_plots(angles_df, results.get('metadata', {}))
            self._generate_percentile_plots(angles_df)

        # Get frameworks results (they're nested under 'frameworks' key)
        frameworks_results = results.get('frameworks', {})

        # Log what frameworks are available
        logger.info(f"Frameworks available in results: {list(frameworks_results.keys())}")

        # Generate framework-specific visualizations
        if 'HIPE' in enabled_frameworks and 'HIPE' in frameworks_results:
            logger.info("Generating HIPE-specific visualizations...")
            self._generate_hipe_plots(frameworks_results['HIPE'])

        if 'WERGONOMICS' in enabled_frameworks and 'WERGONOMICS' in frameworks_results:
            logger.info("Generating Wergonomics-specific visualizations...")
            self._generate_wergonomics_plots(frameworks_results['WERGONOMICS'])

        if 'RULA' in enabled_frameworks and 'RULA' in frameworks_results:
            logger.info("Generating RULA-specific visualizations...")
            self._generate_rula_plots(frameworks_results['RULA'])

        if 'REBA' in enabled_frameworks and 'REBA' in frameworks_results:
            logger.info("Generating REBA-specific visualizations...")
            self._generate_reba_plots(frameworks_results['REBA'])

        if 'RAMP' in enabled_frameworks and 'RAMP' in frameworks_results:
            logger.info("Generating RAMP-specific visualizations...")
            self._generate_ramp_plots(frameworks_results['RAMP'])

        # Generate combined summary if multiple frameworks
        if len(enabled_frameworks) > 1:
            self._generate_combined_summary(frameworks_results, enabled_frameworks)

        logger.info(f"\n✅ Generated {len(self.generated_files)} visualizations")
        logger.info(f"   Saved to: {self.output_dir}")

        return self.generated_files

    def _save_figure(self, fig: plt.Figure, filename: str) -> None:
        """
        Save figure to disk and track generated file.

        Args:
            fig: Matplotlib figure
            filename: Output filename (without extension)
        """
        filepath = self.output_dir / f"{filename}.{self.fmt}"
        fig.savefig(filepath, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        self.generated_files.append(str(filepath))
        logger.debug(f"  ✅ Saved: {filepath.name}")

    def _generate_timeseries_plots(self,
                                   angles_df: pd.DataFrame,
                                   metadata: Dict) -> None:
        """
        Generate time series plots for all joints.

        Args:
            angles_df: DataFrame with angle data
            metadata: Analysis metadata (fps, duration)
        """
        logger.debug("Generating time series plots...")

        # Get angle columns
        angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

        if not angle_cols:
            logger.warning("No angle columns found for time series")
            return

        # Create time array
        if 'timestamp' in angles_df.columns:
            time = angles_df['timestamp'].values
            time_label = 'Time (seconds)'
        else:
            time = np.arange(len(angles_df))
            time_label = 'Frame'

        # Calculate grid layout
        n_cols = 2
        n_rows = (len(angle_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

        for i, col in enumerate(angle_cols):
            if i < len(axes):
                joint_name = col.replace('_angle', '').replace('_', ' ').title()

                # Plot angle data
                axes[i].plot(time, angles_df[col].values,
                             linewidth=1, color='#3498db', alpha=0.7)

                # Add rolling mean for smoother visualization
                if len(angles_df) > 50:
                    rolling_mean = angles_df[col].rolling(window=10, center=True).mean()
                    axes[i].plot(time, rolling_mean.values,
                                 linewidth=2, color='#c0392b', label='10-frame average')

                axes[i].set_xlabel(time_label)
                axes[i].set_ylabel('Angle (degrees)')
                axes[i].set_title(joint_name)
                axes[i].grid(True, alpha=0.3)

                # Add threshold lines with labels
                if 'elbow' in col or 'shoulder' in col:
                    thresholds = [30, 60, 90]
                    colors = ['#e67e22', '#c0392b', '#8e44ad']
                    labels = ['30° (moderate)', '60° (high)', '90° (very high)']
                else:
                    thresholds = [20, 45, 60]
                    colors = ['#f39c12', '#e67e22', '#c0392b']
                    labels = ['20°', '45°', '60°']

                for thresh, color, label in zip(thresholds, colors, labels):
                    axes[i].axhline(y=thresh, color=color, linestyle='--',
                                    alpha=0.5, linewidth=1, label=label)

                if i == 0:  # Only add legend to first subplot
                    axes[i].legend(loc='upper right', fontsize=8)

        # Hide unused subplots
        for i in range(len(angle_cols), len(axes)):
            axes[i].set_visible(False)

        plt.suptitle('Joint Angles Over Time', fontsize=16, y=0.98)
        plt.tight_layout()

        self._save_figure(fig, 'timeseries_all_joints')

    def _generate_percentile_plots(self, angles_df: pd.DataFrame) -> None:
        """
        Generate percentile analysis plots (including P10 for research).

        Args:
            angles_df: DataFrame with angle data
        """
        logger.debug("Generating percentile plots...")

        # Get angle columns
        angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

        if not angle_cols:
            return

        # Calculate percentiles
        percentiles = [10, 25, 50, 75, 90, 95]
        data = []
        joint_names = []

        for col in angle_cols:
            joint_name = col.replace('_angle', '').replace('_', ' ').title()
            joint_names.append(joint_name)

            values = angles_df[col].dropna().values
            if len(values) > 0:
                p_values = np.percentile(values, percentiles)
                data.append(p_values)

        if not data:
            return

        data = np.array(data)

        # Create horizontal box plot
        fig, ax = plt.subplots(figsize=(12, max(6, len(joint_names) * 0.4)))

        y_pos = np.arange(len(joint_names))

        for i, (p10, p25, p50, p75, p90, p95) in enumerate(data):
            # Draw line from P10 to P95
            ax.plot([p10, p95], [i, i], color='gray', linewidth=1.5, alpha=0.7)

            # Draw box from P25 to P75
            ax.plot([p25, p75], [i, i], color='#3498db', linewidth=4, alpha=0.7)

            # Mark median
            ax.plot(p50, i, 'o', color='#e74c3c', markersize=8)

            # Add percentile labels
            ax.text(p10 - 2, i - 0.1, f'{p10:.0f}°',
                    ha='right', va='top', fontsize=8, color='gray')
            ax.text(p90 + 2, i - 0.1, f'{p90:.0f}°',
                    ha='left', va='top', fontsize=8, color='gray')

        ax.set_xlabel('Angle (degrees)', fontsize=12)
        ax.set_ylabel('Joint', fontsize=12)
        ax.set_title('Angle Percentiles (P10, P25, P50, P75, P90, P95)',
                     fontsize=14, fontweight='bold')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(joint_names)
        ax.grid(True, alpha=0.3, axis='x')

        # Add threshold lines
        ax.axvline(x=30, color='#e67e22', linestyle='--', alpha=0.5, label='30°')
        ax.axvline(x=60, color='#c0392b', linestyle='--', alpha=0.5, label='60°')
        ax.axvline(x=90, color='#8e44ad', linestyle='--', alpha=0.5, label='90°')

        ax.legend(loc='upper right')

        plt.tight_layout()

        self._save_figure(fig, 'percentile_analysis')

    def _generate_hipe_plots(self, hipe_results: Dict) -> None:
        """
        Generate HIPE-specific visualizations.

        Args:
            hipe_results: HIPE framework results
        """
        logger.info("=" * 50)
        logger.info("GENERATING HIPE VISUALIZATIONS")
        logger.info("=" * 50)

        # Print what we received
        logger.info(f"HIPE results keys: {list(hipe_results.keys())}")

        metrics = hipe_results.get('metrics', {})
        logger.info(f"Metrics keys: {list(metrics.keys())}")

        # DEBUG: Print ALL velocity data keys
        if 'velocity_categories' in metrics:
            vel_data = metrics['velocity_categories']
            logger.info(f"ALL velocity data keys: {list(vel_data.keys())}")
            for key in vel_data.keys():
                logger.info(f"  {key}: {vel_data[key]}")

        # 1. Arm elevation exposure plot
        if 'arm_elevation' in metrics:
            logger.info("  ✅ arm_elevation found")
            self._plot_arm_elevation(metrics['arm_elevation'])
        else:
            logger.warning("  ❌ arm_elevation missing")

        # 2. Trunk flexion exposure plot
        if 'trunk_flexion' in metrics and metrics['trunk_flexion']:
            logger.info("  ✅ trunk_flexion found")
            self._plot_trunk_flexion(metrics['trunk_flexion'])
        else:
            logger.warning("  ❌ trunk_flexion missing")

        # 3. Velocity categories plot
        if 'velocity_categories' in metrics:
            logger.info("  ✅ velocity_categories found")

            # ===== ADD THIS DEBUG CODE =====
            velocity_data = metrics['velocity_categories']
            logger.info(f"  velocity_data type: {type(velocity_data)}")
            logger.info(
                f"  velocity_data keys: {list(velocity_data.keys()) if isinstance(velocity_data, dict) else 'Not a dict'}")

            # Check first item if it's a dict
            if isinstance(velocity_data, dict) and velocity_data:
                first_key = list(velocity_data.keys())[0]
                first_val = velocity_data[first_key]
                logger.info(f"  Sample from '{first_key}': {first_val}")
                logger.info(f"    - low: {first_val.get('low', 'N/A')}")
                logger.info(f"    - medium: {first_val.get('medium', 'N/A')}")
                logger.info(f"    - high: {first_val.get('high', 'N/A')}")

            self._plot_velocity_categories(velocity_data)
        else:
            logger.warning("  ❌ velocity_categories missing")

        # 4. Recovery metrics plot
        if 'recovery' in metrics:
            logger.info("  ✅ recovery found")
            self._plot_recovery_metrics(metrics['recovery'])
        else:
            logger.warning("  ❌ recovery missing")

        # 5. Action level flags plot
        if 'action_levels' in hipe_results:
            logger.info("  ✅ action_levels found")
            self._plot_action_levels(hipe_results['action_levels'])
        else:
            logger.warning("  ❌ action_levels missing")

    def _plot_arm_elevation(self, arm_data: Dict) -> None:
        """
        Plot arm elevation exposure (time above 30°,60°,90°).

        Args:
            arm_data: Arm elevation metrics
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Prepare data
        joints = []
        time_30, time_60, time_90 = [], [], []

        for joint, thresholds in arm_data.items():
            # Clean joint name for display
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'L ')
                           .replace('right_', 'R ')
                           .replace('shoulder_abduction', 'shoulder')
                           .replace('elbow', 'Elbow')
                           .replace('shoulder', 'Shoulder'))
            joints.append(clean_joint)

            # Get values with safe defaults
            time_30.append(float(thresholds.get(30, 0)))
            time_60.append(float(thresholds.get(60, 0)))
            time_90.append(float(thresholds.get(90, 0)))

        if not joints:
            logger.warning("No arm elevation data to plot")
            plt.close(fig)
            return

        x = np.arange(len(joints))
        width = 0.25

        # Create bars
        bars30 = ax.bar(x - width, time_30, width, label='>30°',
                        color='#3498db', edgecolor='white', linewidth=1)
        bars60 = ax.bar(x, time_60, width, label='>60°',
                        color='#e67e22', edgecolor='white', linewidth=1)
        bars90 = ax.bar(x + width, time_90, width, label='>90°',
                        color='#c0392b', edgecolor='white', linewidth=1)

        # Add action level lines
        ax.axhline(y=50, color='#2980b9', linestyle='--', alpha=0.7,
                   label='Action 30° (50%)')
        ax.axhline(y=10, color='#c0392b', linestyle='--', alpha=0.7,
                   label='Action 60° (10%)')

        # Add value labels on bars
        for i, (v30, v60, v90) in enumerate(zip(time_30, time_60, time_90)):
            if v30 > 0:
                ax.text(i - width, v30 + 1, f'{v30:.0f}%',
                        ha='center', va='bottom', fontsize=8)
            if v60 > 0:
                ax.text(i, v60 + 1, f'{v60:.0f}%',
                        ha='center', va='bottom', fontsize=8)
            if v90 > 0:
                ax.text(i + width, v90 + 1, f'{v90:.0f}%',
                        ha='center', va='bottom', fontsize=8)

        # Customize plot
        ax.set_xlabel('Joint')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('HIPE: Arm Elevation Exposure\n(Arvidsson et al. 2021)',
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')

        # Calculate max value safely
        all_values = time_30 + time_60 + time_90
        max_value = max(all_values) if all_values else 100
        ax.set_ylim(0, max_value * 1.15)

        # Highlight bars that exceed action levels
        for i, (j30, j60) in enumerate(zip(time_30, time_60)):
            if j30 > 50:
                bars30[i].set_edgecolor('red')
                bars30[i].set_linewidth(2)
            if j60 > 10:
                bars60[i].set_edgecolor('red')
                bars60[i].set_linewidth(2)

        plt.tight_layout()

        self._save_figure(fig, 'hipe_arm_elevation')

    def _plot_trunk_flexion(self, trunk_data: Dict) -> None:
        """
        Plot trunk flexion exposure (time above 30°,45°,60°,90°).

        Args:
            trunk_data: Trunk flexion metrics
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Prepare data - handle both dict formats
        if isinstance(trunk_data, dict):
            # Check if it's a nested dict (joint -> thresholds) or direct thresholds
            if trunk_data and isinstance(next(iter(trunk_data.values())), dict):
                # Nested format with joints - take the first joint's data
                first_joint = list(trunk_data.keys())[0]
                trunk_data = trunk_data[first_joint]
                logger.info(f"Using trunk data from joint: {first_joint}")

        # Get thresholds and values
        thresholds = []
        times = []
        for k, v in trunk_data.items():
            if isinstance(k, (int, float)) or k.isdigit():
                thresholds.append(int(k))
                times.append(float(v))

        if not thresholds:
            logger.warning("No valid trunk flexion data to plot")
            plt.close(fig)
            return

        # Sort by threshold
        sorted_data = sorted(zip(thresholds, times))
        thresholds, times = zip(*sorted_data)

        # Color gradient based on risk
        colors = ['#2ecc71', '#f1c40f', '#e67e22', '#c0392b']

        # Create bars
        bars = ax.bar([str(t) for t in thresholds], times,
                      color=colors[:len(thresholds)],
                      edgecolor='white', linewidth=1, alpha=0.8)

        # Add action level line for 45°
        ax.axhline(y=12.5, color='red', linestyle='--', alpha=0.7,
                   label='Action 45° (12.5%)')

        # Add value labels on bars
        for bar, time in zip(bars, times):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                        f'{time:.1f}%', ha='center', va='bottom', fontsize=10)

        # Customize plot
        ax.set_xlabel('Flexion Threshold')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('HIPE: Trunk Flexion Exposure\n(Lind et al. 2020)',
                     fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, max(times) * 1.15)

        plt.tight_layout()

        self._save_figure(fig, 'hipe_trunk_flexion')

    def _plot_velocity_categories(self, velocity_data: Dict) -> None:
        """
        Plot velocity category distributions for left and right arms.

        Args:
            velocity_data: Dictionary with keys like 'left_elbow_angle', 'right_elbow_angle', etc.
        """
        if not velocity_data:
            logger.warning("No velocity data to plot")
            return

        logger.info(f"Velocity data keys: {list(velocity_data.keys())}")

        # Separate left and right data
        left_data = None
        right_data = None
        left_label = "Left Arm"
        right_label = "Right Arm"

        # Also track shoulder data specifically
        left_shoulder_data = None
        right_shoulder_data = None

        for joint, data in velocity_data.items():
            joint_lower = joint.lower()
            if 'left' in joint_lower:
                if 'shoulder' in joint_lower:
                    left_shoulder_data = data
                    left_label = "Left Shoulder"
                else:
                    left_data = data
                    left_label = joint.replace('_angle', '').replace('left_', '').replace('_',
                                                                                          ' ').title() or "Left Arm"
            elif 'right' in joint_lower:
                if 'shoulder' in joint_lower:
                    right_shoulder_data = data
                    right_label = "Right Shoulder"
                else:
                    right_data = data
                    right_label = joint.replace('_angle', '').replace('right_', '').replace('_',
                                                                                            ' ').title() or "Right Arm"

        # Determine what to plot
        if left_shoulder_data and right_shoulder_data:
            # Plot both shoulders
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            self._plot_single_velocity_pie(axes[0], left_shoulder_data, left_label)
            self._plot_single_velocity_pie(axes[1], right_shoulder_data, right_label)
            plt.suptitle('HIPE: Shoulder Movement Velocity Categories\n(Forsman et al. 2022)',
                         fontsize=14, fontweight='bold', y=1.05)
        elif left_data and right_data:
            # Plot both arms (elbows)
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            self._plot_single_velocity_pie(axes[0], left_data, left_label)
            self._plot_single_velocity_pie(axes[1], right_data, right_label)
            plt.suptitle('HIPE: Arm Movement Velocity Categories\n(Forsman et al. 2022)',
                         fontsize=14, fontweight='bold', y=1.05)
        elif left_shoulder_data:
            # Plot only left shoulder
            fig, ax = plt.subplots(figsize=(8, 5))
            self._plot_single_velocity_pie(ax, left_shoulder_data, left_label)
            plt.suptitle(f'HIPE: {left_label} Velocity Categories\n(Forsman et al. 2022)',
                         fontsize=14, fontweight='bold', y=1.05)
        elif right_shoulder_data:
            # Plot only right shoulder
            fig, ax = plt.subplots(figsize=(8, 5))
            self._plot_single_velocity_pie(ax, right_shoulder_data, right_label)
            plt.suptitle(f'HIPE: {right_label} Velocity Categories\n(Forsman et al. 2022)',
                         fontsize=14, fontweight='bold', y=1.05)
        else:
            logger.warning("No recognizable left/right velocity data to plot")
            return

        plt.tight_layout()
        self._save_figure(fig, 'hipe_velocity_categories')

    def _plot_single_velocity_pie(self, ax, data, title):
        """Helper to plot a single velocity pie chart."""
        colors = ['#27ae60', '#f39c12', '#c0392b']
        categories = ['Low\n(<2.5°/s)', 'Medium', 'High\n(>45°/s)']

        values = [
            float(data.get('low', 0)),
            float(data.get('medium', 0)),
            float(data.get('high', 0))
        ]

        logger.info(f"Plotting {title} with values: {values}")

        # Check if all values are zero
        if sum(values) == 0:
            ax.text(0.5, 0.5, 'No velocity data',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=12, color='gray')
            ax.set_title(title, fontsize=12, fontweight='bold')
            return

        # Check if values sum to 100 (allow small rounding errors)
        total = sum(values)
        if abs(total - 100) > 0.1:
            logger.warning(f"Values sum to {total}, not 100. Normalizing...")
            # Normalize to 100
            values = [v / total * 100 for v in values]

        wedges, texts, autotexts = ax.pie(
            values, labels=categories, colors=colors,
            autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 10}
        )
        # Make autopct text white and bold
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax.set_title(title, fontsize=12, fontweight='bold')

    def _plot_recovery_metrics(self, recovery_data: Dict) -> None:
        """
        Plot neutral recovery metrics.

        Args:
            recovery_data: Recovery metrics
        """
        if not recovery_data:
            logger.warning("No recovery data to plot")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Prepare data
        joints = []
        frequencies = []
        total_times = []

        for joint, metrics in recovery_data.items():
            clean_joint = (joint.replace('_angle', '')
                           .replace('left_', 'L ')
                           .replace('right_', 'R ')
                           .replace('shoulder_abduction', 'shoulder')
                           .replace('elbow', 'Elbow')
                           .replace('shoulder', 'Shoulder'))
            joints.append(clean_joint)
            frequencies.append(float(metrics.get('frequency_per_minute', 0)))
            total_times.append(float(metrics.get('total_recovery_time', 0)))

        if not joints:
            logger.warning("No recovery data to plot")
            plt.close(fig)
            return

        x = np.arange(len(joints))
        width = 0.6

        # Frequency plot
        bars1 = ax1.bar(x, frequencies, width, color='#3498db', alpha=0.7)
        ax1.set_xlabel('Joint')
        ax1.set_ylabel('Recovery Periods per Minute')
        ax1.set_title('Neutral Recovery Frequency', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(joints, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, freq in zip(bars1, frequencies):
            height = bar.get_height()
            if height > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{freq:.2f}', ha='center', va='bottom', fontsize=9)

        # Total time plot
        bars2 = ax2.bar(x, total_times, width, color='#2ecc71', alpha=0.7)
        ax2.set_xlabel('Joint')
        ax2.set_ylabel('Total Recovery Time (seconds)')
        ax2.set_title('Time in Neutral Posture', fontsize=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels(joints, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, time_val in zip(bars2, total_times):
            height = bar.get_height()
            if height > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2., height,
                         f'{time_val:.1f}s', ha='center', va='bottom', fontsize=9)

        plt.suptitle('HIPE: Neutral Posture Recovery\n(>3 seconds in <20° posture)',
                     fontsize=14, fontweight='bold', y=1.05)

        plt.tight_layout()

        self._save_figure(fig, 'hipe_recovery_metrics')

    def _plot_action_levels(self, action_levels: Dict) -> None:
        """
        Plot action level exceedance flags.

        Args:
            action_levels: Dictionary of action level flags
        """
        # Filter only exceeded flags
        exceeded_flags = {k: v for k, v in action_levels.items() if v}

        if not exceeded_flags:
            # Create a simple "all clear" figure
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, '✓ All Action Levels Within Limits',
                    ha='center', va='center', fontsize=14,
                    color='green', fontweight='bold', transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_title('HIPE: Action Level Status', fontsize=14, fontweight='bold')
            self._save_figure(fig, 'hipe_action_levels')
            return

        fig, ax = plt.subplots(figsize=(10, max(4, len(exceeded_flags) * 0.5)))

        # Prepare data
        flags = []
        colors = []

        for flag in exceeded_flags.keys():
            # Clean flag name for display
            if '30_exceeded' in flag:
                clean_flag = 'Arm >30° Exceeded'
            elif '60_exceeded' in flag:
                clean_flag = 'Arm >60° Exceeded'
            elif 'trunk_45_exceeded' in flag:
                clean_flag = 'Trunk >45° Exceeded'
            else:
                clean_flag = flag.replace('_', ' ').replace('exceeded', '').title()

            flags.append(clean_flag)
            colors.append('#c0392b')  # Red for exceeded

        y_pos = np.arange(len(flags))

        # Create horizontal bars
        bars = ax.barh(y_pos, [1] * len(flags), color=colors, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(flags, fontsize=11)
        ax.set_xlim(0, 1.5)
        ax.set_xticks([])
        ax.set_title('HIPE: Action Level Exceedances\n(Arvidsson et al. 2021)',
                     fontsize=14, fontweight='bold')

        # Add status labels
        for i, (bar, flag) in enumerate(zip(bars, flags)):
            ax.text(1.1, i, '⚠️ EXCEEDED', va='center', fontsize=11,
                    color='red', fontweight='bold')

        # Add vertical line at 1
        ax.axvline(x=1, color='gray', linestyle='--', alpha=0.5)

        plt.tight_layout()

        self._save_figure(fig, 'hipe_action_levels')

    def _generate_rula_plots(self, rula_results: Dict) -> None:
        """
        Generate RULA-specific visualizations.

        Args:
            rula_results: RULA framework results
        """
        logger.debug("Generating RULA visualizations...")

        metrics = rula_results.get('metrics', {})
        distribution = metrics.get('score_distribution', {})

        # RULA Score Distribution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Bar chart of score distribution
        scores = []
        counts = []
        for score in range(1, 8):
            score_str = str(score)
            if score_str in distribution:
                scores.append(score)
                counts.append(distribution[score_str]['percentage'])

        colors = ['#27ae60', '#2ecc71', '#f1c40f', '#f39c12', '#e67e22', '#c0392b', '#8e44ad']
        bars = ax1.bar(scores, counts, color=colors[:len(scores)])
        ax1.set_xlabel('RULA Score')
        ax1.set_ylabel('Percentage of Time (%)')
        ax1.set_title('RULA Score Distribution', fontsize=12)
        ax1.set_xticks(scores)
        ax1.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 1,
                     f'{count:.1f}%', ha='center', va='bottom', fontsize=9)

        # Pie chart of risk categories
        time_acceptable = metrics.get('time_acceptable', 0) * 100
        time_investigation = metrics.get('time_investigation', 0) * 100
        time_changes = metrics.get('time_changes_needed', 0) * 100

        categories = ['Acceptable (1-3)', 'Investigate (4-5)', 'Changes Needed (6-7)']
        values = [time_acceptable, time_investigation, time_changes]
        colors_pie = ['#27ae60', '#f39c12', '#c0392b']

        wedges, texts, autotexts = ax2.pie(
            values, labels=categories, colors=colors_pie,
            autopct='%1.1f%%', startangle=90
        )
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')

        ax2.set_title('RULA Risk Categories', fontsize=12)

        plt.suptitle(f'RULA Assessment Summary\nMean Score: {metrics.get("mean_score", 0):.2f}/7',
                     fontsize=14, fontweight='bold', y=1.05)

        plt.tight_layout()

        self._save_figure(fig, 'rula_analysis')

    def _generate_reba_plots(self, reba_results: Dict) -> None:
        """
        Generate REBA-specific visualizations.

        Args:
            reba_results: REBA framework results
        """
        logger.debug("Generating REBA visualizations...")

        metrics = reba_results.get('metrics', {})
        risk_dist = reba_results.get('risk_distribution', {})
        action_levels = reba_results.get('action_levels', {})

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Score distribution histogram
        scores = metrics.get('scores', [])
        if scores:
            ax1.hist(scores, bins=15, range=(1, 16),
                     color='#3498db', edgecolor='white', alpha=0.7)
            ax1.axvline(x=metrics.get('mean_score', 0), color='red',
                        linestyle='--', linewidth=2, label=f"Mean: {metrics.get('mean_score', 0):.2f}")
        ax1.set_xlabel('REBA Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('REBA Score Distribution', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Risk level distribution pie chart
        risk_levels = ['negligible', 'low', 'medium', 'high', 'very_high']
        risk_labels = ['Negligible', 'Low', 'Medium', 'High', 'Very High']
        risk_values = [risk_dist.get(level, {}).get('percentage', 0) for level in risk_levels]
        risk_colors = ['#27ae60', '#2ecc71', '#f39c12', '#e67e22', '#c0392b']

        # Filter out zero values
        non_zero = [(label, val, color) for label, val, color in zip(risk_labels, risk_values, risk_colors) if val > 0]
        if non_zero:
            labels, values, colors = zip(*non_zero)
            wedges, texts, autotexts = ax2.pie(
                values, labels=labels, colors=colors,
                autopct='%1.1f%%', startangle=90
            )
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')

        ax2.set_title('REBA Risk Level Distribution', fontsize=12)

        plt.suptitle(f'REBA Assessment Summary\nMean Score: {metrics.get("mean_score", 0):.2f}/15',
                     fontsize=14, fontweight='bold', y=1.05)

        plt.tight_layout()

        self._save_figure(fig, 'reba_analysis')

    def _generate_ramp_plots(self, ramp_results: Dict) -> None:
        """
        Generate RAMP-specific visualizations.

        Args:
            ramp_results: RAMP framework results
        """
        logger.debug("Generating RAMP visualizations...")

        metrics = ramp_results.get('metrics', {})
        time_by_risk = ramp_results.get('time_by_risk_level', {})
        score_dist = ramp_results.get('score_distribution', {})

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Score distribution bar chart
        scores = []
        percentages = []
        colors = []

        for level in ['level_1', 'level_2', 'level_3', 'level_4', 'level_5']:
            if level in score_dist:
                scores.append(score_dist[level]['score'])
                percentages.append(score_dist[level]['percentage'])
                colors.append(self.colors['RAMP'][level])

        bars = ax1.bar(scores, percentages, color=colors, alpha=0.8)
        ax1.set_xlabel('RAMP Score')
        ax1.set_ylabel('Percentage of Time (%)')
        ax1.set_title('RAMP Score Distribution', fontsize=12)
        ax1.set_xticks(scores)
        ax1.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, pct in zip(bars, percentages):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 1,
                     f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)

        # Time by risk level bar chart
        risk_levels = ['acceptable', 'low_risk', 'medium_risk', 'high_risk', 'very_high_risk']
        risk_labels = ['Acceptable', 'Low', 'Medium', 'High', 'Very High']
        risk_times = [time_by_risk.get(level, 0) * 100 for level in risk_levels]
        risk_colors = ['#27ae60', '#2ecc71', '#f39c12', '#e67e22', '#c0392b']

        bars = ax2.bar(risk_labels, risk_times, color=risk_colors, alpha=0.8)
        ax2.set_xlabel('Risk Level')
        ax2.set_ylabel('Percentage of Time (%)')
        ax2.set_title('Time Spent in Each Risk Level', fontsize=12)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.tick_params(axis='x', rotation=45)

        # Add value labels
        for bar, time in zip(bars, risk_times):
            height = bar.get_height()
            if height > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2., height + 1,
                         f'{time:.1f}%', ha='center', va='bottom', fontsize=9)

        # Add action required info
        action_required = time_by_risk.get('action_required', 0) * 100
        urgent_action = time_by_risk.get('urgent_action', 0) * 100

        plt.suptitle(f'RAMP Assessment Summary\n'
                     f'Mean Score: {metrics.get("mean_score", 0):.2f}/5 | '
                     f'Action Required: {action_required:.1f}% | '
                     f'Urgent: {urgent_action:.1f}%',
                     fontsize=14, fontweight='bold', y=1.1)

        plt.tight_layout()

        self._save_figure(fig, 'ramp_analysis')

    def _generate_wergonomics_plots(self, werg_results: Dict) -> None:
        """
        Generate Wergonomics-specific visualizations.
        
        Args:
            werg_results: Wergonomics framework results
        """
        logger.info("="*50)
        logger.info("GENERATING WERGONOMICS VISUALIZATIONS")
        logger.info("="*50)
        
        # 1. Compliance status overview
        self._plot_wergonomics_compliance(werg_results)
        
        # 2. Risk zone heatmap
        self._plot_wergonomics_risk_zones(werg_results)
        
        # 3. Arm elevation (same as HIPE but with compliance overlay)
        metrics = werg_results.get('metrics', {})
        if 'arm_elevation' in metrics:
            self._plot_wergonomics_arm_elevation(metrics['arm_elevation'], 
                                                  werg_results.get('action_levels', {}))
        
        # 4. Trunk flexion (same as HIPE but with compliance overlay)
        if 'trunk_flexion' in metrics:
            self._plot_wergonomics_trunk_flexion(metrics['trunk_flexion'],
                                                  werg_results.get('action_levels', {}))
    
    def _plot_wergonomics_compliance(self, results: Dict) -> None:
        """
        Plot compliance status overview.
        
        Args:
            results: Wergonomics results
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        action_levels = results.get('action_levels', {})
        compliant = action_levels.get('compliant', True)
        violations = action_levels.get('violations', [])
        warnings = action_levels.get('warnings', [])
        
        # Left: Compliance status gauge
        status_text = '✓ COMPLIANT' if compliant else '⚠️ NON-COMPLIANT'
        status_color = self.colors['WERGONOMICS']['green'] if compliant else self.colors['WERGONOMICS']['red']
        
        ax1.text(0.5, 0.6, status_text, ha='center', va='center',
                fontsize=24, fontweight='bold', color=status_color,
                transform=ax1.transAxes)
        
        # Add counts
        info_text = f"Violations: {len(violations)}\nWarnings: {len(warnings)}"
        ax1.text(0.5, 0.3, info_text, ha='center', va='center',
                fontsize=14, transform=ax1.transAxes)
        
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        ax1.set_title('Compliance Status', fontsize=14, fontweight='bold')
        
        # Right: Violations and warnings breakdown
        if violations or warnings:
            categories = []
            counts = []
            colors = []
            
            if violations:
                categories.append('Violations')
                counts.append(len(violations))
                colors.append(self.colors['WERGONOMICS']['red'])
            
            if warnings:
                categories.append('Warnings')
                counts.append(len(warnings))
                colors.append(self.colors['WERGONOMICS']['orange'])
            
            bars = ax2.bar(categories, counts, color=colors, alpha=0.7)
            ax2.set_ylabel('Count')
            ax2.set_title('Action Level Issues', fontsize=12)
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, '✓ No Issues Detected',
                    ha='center', va='center', fontsize=16, color='green',
                    transform=ax2.transAxes, fontweight='bold')
            ax2.set_xlim(0, 1)
            ax2.set_ylim(0, 1)
            ax2.axis('off')
            ax2.set_title('Action Level Issues', fontsize=12)
        
        plt.suptitle('Wergonomics: Compliance Overview',
                    fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        self._save_figure(fig, 'wergonomics_compliance')
    
    def _plot_wergonomics_risk_zones(self, results: Dict) -> None:
        """
        Plot risk zone heatmap.
        
        Args:
            results: Wergonomics results
        """
        risk_zones = results.get('risk_zones', {})
        
        if not risk_zones:
            logger.warning("No risk zone data to plot")
            return
        
        fig, ax = plt.subplots(figsize=(12, max(6, len(risk_zones) * 0.5)))
        
        # Group by risk level
        zones_by_level = {'green': [], 'yellow': [], 'orange': [], 'red': []}
        for joint, zone in risk_zones.items():
            clean_joint = (joint.replace('_angle', '')
                          .replace('left_', 'L ')
                          .replace('right_', 'R ')
                          .replace('shoulder_abduction', 'Shoulder'))
            zones_by_level[zone].append(clean_joint)
        
        # Create horizontal bars
        y_pos = 0
        joint_positions = {}
        
        for zone_level in ['red', 'orange', 'yellow', 'green']:
            joints = zones_by_level[zone_level]
            for joint in joints:
                joint_positions[joint] = y_pos
                y_pos += 1
        
        # Plot bars
        for joint, y in joint_positions.items():
            # Find zone for this joint
            zone = None
            for z, joints in zones_by_level.items():
                if joint in joints:
                    zone = z
                    break
            
            if zone:
                color = self.colors['WERGONOMICS'][zone]
                ax.barh(y, 1, color=color, alpha=0.7, height=0.8)
                
                # Add zone label
                zone_labels = {
                    'green': '🟢 Acceptable',
                    'yellow': '🟡 Caution',
                    'orange': '🟠 Warning',
                    'red': '🔴 Critical'
                }
                ax.text(1.05, y, zone_labels[zone], va='center', fontsize=10)
        
        # Set joint labels
        ax.set_yticks(list(joint_positions.values()))
        ax.set_yticklabels(list(joint_positions.keys()))
        ax.set_xlim(0, 1.5)
        ax.set_xticks([])
        ax.set_xlabel('')
        ax.set_title('Wergonomics: Risk Zone Classification',
                    fontsize=14, fontweight='bold')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=self.colors['WERGONOMICS']['green'], label='🟢 Acceptable'),
            Patch(facecolor=self.colors['WERGONOMICS']['yellow'], label='🟡 Caution'),
            Patch(facecolor=self.colors['WERGONOMICS']['orange'], label='🟠 Warning'),
            Patch(facecolor=self.colors['WERGONOMICS']['red'], label='🔴 Critical')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        
        plt.tight_layout()
        
        self._save_figure(fig, 'wergonomics_risk_zones')
    
    def _plot_wergonomics_arm_elevation(self, arm_data: Dict, action_levels: Dict) -> None:
        """
        Plot arm elevation with compliance indicators.
        
        Args:
            arm_data: Arm elevation metrics
            action_levels: Action level compliance data
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        joints = []
        time_30, time_60, time_90 = [], [], []
        
        for joint, thresholds in arm_data.items():
            clean_joint = (joint.replace('_angle', '')
                          .replace('left_', 'L ')
                          .replace('right_', 'R ')
                          .replace('shoulder_abduction', 'Shoulder'))
            joints.append(clean_joint)
            
            time_30.append(float(thresholds.get(30, 0)))
            time_60.append(float(thresholds.get(60, 0)))
            time_90.append(float(thresholds.get(90, 0)))
        
        if not joints:
            plt.close(fig)
            return
        
        x = np.arange(len(joints))
        width = 0.25
        
        bars30 = ax.bar(x - width, time_30, width, label='>30°', color='#3498db')
        bars60 = ax.bar(x, time_60, width, label='>60°', color='#e67e22')
        bars90 = ax.bar(x + width, time_90, width, label='>90°', color='#c0392b')
        
        # Add action level lines
        ax.axhline(y=50, color='#2980b9', linestyle='--', alpha=0.7, label='Action 30° (50%)')
        ax.axhline(y=10, color='#c0392b', linestyle='--', alpha=0.7, label='Action 60° (10%)')
        
        # Highlight non-compliant bars
        flags = action_levels.get('flags', {})
        for i, joint_orig in enumerate(arm_data.keys()):
            if f"{joint_orig}_30_exceeded" in flags:
                bars30[i].set_edgecolor('red')
                bars30[i].set_linewidth(3)
            if f"{joint_orig}_60_exceeded" in flags:
                bars60[i].set_edgecolor('red')
                bars60[i].set_linewidth(3)
        
        ax.set_xlabel('Joint')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('Wergonomics: Arm Elevation Compliance\n(Arvidsson et al. 2021)',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        self._save_figure(fig, 'wergonomics_arm_elevation')
    
    def _plot_wergonomics_trunk_flexion(self, trunk_data: Dict, action_levels: Dict) -> None:
        """
        Plot trunk flexion with compliance indicators.
        
        Args:
            trunk_data: Trunk flexion metrics
            action_levels: Action level compliance data
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        thresholds = [30, 45, 60, 90]
        times = [trunk_data.get(t, 0) for t in thresholds]
        
        colors = ['#2ecc71', '#f1c40f', '#e67e22', '#c0392b']
        bars = ax.bar([str(t) for t in thresholds], times, color=colors, alpha=0.8)
        
        # Add action level line
        ax.axhline(y=12.5, color='red', linestyle='--', alpha=0.7, label='Action 45° (12.5%)')
        
        # Highlight non-compliant bar
        flags = action_levels.get('flags', {})
        if 'trunk_45_exceeded' in flags:
            bars[1].set_edgecolor('red')  # 45° is index 1
            bars[1].set_linewidth(3)
        
        # Add value labels
        for bar, time in zip(bars, times):
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{time:.1f}%', ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('Flexion Threshold')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('Wergonomics: Trunk Flexion Compliance\n(Lind et al. 2020)',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        self._save_figure(fig, 'wergonomics_trunk_flexion')

    def _generate_combined_summary(self,
                                   frameworks_results: Dict,
                                   enabled_frameworks: List[str]) -> None:
        """
        Generate combined summary plot for multiple frameworks.

        Args:
            frameworks_results: Dictionary of framework results (from 'frameworks' key)
            enabled_frameworks: List of enabled frameworks
        """
        logger.debug("Generating combined summary plot...")

        # Determine grid layout based on number of frameworks
        n_frameworks = len(enabled_frameworks)
        n_cols = min(2, n_frameworks)
        n_rows = (n_frameworks + n_cols - 1) // n_cols

        fig = plt.figure(figsize=(15, 5 * n_rows))
        gs = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.3, wspace=0.3)

        plot_idx = 0

        for fw_name in enabled_frameworks:
            if fw_name not in frameworks_results:
                logger.warning(f"Framework {fw_name} not found in results, skipping")
                continue

            row = plot_idx // n_cols
            col = plot_idx % n_cols
            ax = fig.add_subplot(gs[row, col])

            if fw_name == 'HIPE':
                self._plot_hipe_summary(ax, frameworks_results[fw_name])
            elif fw_name == 'WERGONOMICS':
                self._plot_wergonomics_summary(ax, frameworks_results[fw_name])
            elif fw_name == 'RULA':
                self._plot_rula_summary(ax, frameworks_results[fw_name])
            elif fw_name == 'REBA':
                self._plot_reba_summary(ax, frameworks_results[fw_name])
            elif fw_name == 'RAMP':
                self._plot_ramp_summary(ax, frameworks_results[fw_name])

            ax.set_title(fw_name, fontsize=14, fontweight='bold')
            plot_idx += 1

        # Hide unused subplots
        for i in range(plot_idx, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            fig.add_subplot(gs[row, col]).set_visible(False)

        plt.suptitle('Multi-Framework Ergonomic Assessment Summary',
                     fontsize=16, fontweight='bold', y=0.98)

        plt.tight_layout()

        self._save_figure(fig, 'combined_framework_summary')

    def _plot_hipe_summary(self, ax: plt.Axes, results: Dict) -> None:
        """Plot HIPE summary on given axes."""
        metrics = results.get('metrics', {})
        action_levels = results.get('action_levels', {})

        # Get average arm >60° time
        arm_data = metrics.get('arm_elevation', {})
        arm_60_values = [d.get(60, 0) for d in arm_data.values()]
        avg_arm_60 = np.mean(arm_60_values) if arm_60_values else 0

        # Get trunk >45° time - handle both dict formats
        trunk_data = metrics.get('trunk_flexion', {})
        if isinstance(trunk_data, dict):
            # Check if it's a nested dict (joint -> thresholds) or direct thresholds
            if trunk_data and isinstance(next(iter(trunk_data.values())), dict):
                # Nested format, take first joint
                first_joint = list(trunk_data.keys())[0]
                trunk_45 = trunk_data[first_joint].get(45, 0)
            else:
                trunk_45 = trunk_data.get(45, 0)
        else:
            trunk_45 = 0

        # Create summary bar
        categories = ['Arm >60°', 'Trunk >45°']
        values = [avg_arm_60, trunk_45]
        colors = ['#e67e22', '#c0392b']

        bars = ax.bar(categories, values, color=colors, alpha=0.7)

        # Add action level lines
        ax.axhline(y=10, color='#e67e22', linestyle='--', alpha=0.5, label='Arm Action (10%)')
        ax.axhline(y=12.5, color='#c0392b', linestyle='--', alpha=0.5, label='Trunk Action (12.5%)')

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

        # Add exceeded count
        exceeded = sum(1 for v in action_levels.values() if v)
        ax.text(0.5, 0.95, f'Exceeded: {exceeded}', transform=ax.transAxes,
                ha='center', fontsize=10,
                color='red' if exceeded > 0 else 'green',
                fontweight='bold' if exceeded > 0 else 'normal')

        ax.set_ylabel('Time Above Threshold (%)')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(loc='upper right', fontsize=8)

    def _plot_rula_summary(self, ax: plt.Axes, results: Dict) -> None:
        """Plot RULA summary on given axes."""
        metrics = results.get('metrics', {})

        mean_score = metrics.get('mean_score', 0)
        time_changes = metrics.get('time_changes_needed', 0) * 100

        # Create gauge-like visualization
        ax.barh(['RULA Score'], [mean_score], color='#3498db', alpha=0.7)
        ax.set_xlim(1, 7)
        ax.set_xlabel('Score (1-7)')
        ax.text(mean_score + 0.1, 0, f'{mean_score:.1f}', va='center', fontsize=10)

        # Add risk zones
        ax.axvspan(1, 3, alpha=0.2, color='green', label='Acceptable')
        ax.axvspan(3, 5, alpha=0.2, color='yellow', label='Investigate')
        ax.axvspan(5, 7, alpha=0.2, color='red', label='Immediate')

        ax.text(0.5, 0.8, f'Changes Needed: {time_changes:.1f}%',
                transform=ax.transAxes, ha='center', fontsize=9)
        ax.legend(loc='lower right', fontsize=7)

    def _plot_reba_summary(self, ax: plt.Axes, results: Dict) -> None:
        """Plot REBA summary on given axes."""
        metrics = results.get('metrics', {})

        mean_score = metrics.get('mean_score', 0)

        # Create gauge-like visualization
        ax.barh(['REBA Score'], [mean_score], color='#e67e22', alpha=0.7)
        ax.set_xlim(1, 15)
        ax.set_xlabel('Score (1-15)')
        ax.text(mean_score + 0.5, 0, f'{mean_score:.1f}', va='center', fontsize=10)

        # Add action levels
        ax.axvspan(1, 3, alpha=0.2, color='green', label='Level 0-1')
        ax.axvspan(3, 7, alpha=0.2, color='yellow', label='Level 2')
        ax.axvspan(7, 10, alpha=0.2, color='orange', label='Level 3')
        ax.axvspan(10, 15, alpha=0.2, color='red', label='Level 4')

        ax.legend(loc='lower right', fontsize=7)

    def _plot_ramp_summary(self, ax: plt.Axes, results: Dict) -> None:
        """Plot RAMP summary on given axes."""
        metrics = results.get('metrics', {})
        time_by_risk = results.get('time_by_risk_level', {})

        mean_score = metrics.get('mean_score', 0)
        urgent = time_by_risk.get('urgent_action', 0) * 100

        # Create bar for urgent action
        ax.bar(['Urgent Action'], [urgent], color='#c0392b', alpha=0.7)
        ax.set_ylim(0, 100)
        ax.set_ylabel('Time (%)')
        ax.text(0, urgent + 2, f'{urgent:.1f}%', ha='center', fontsize=10)

        ax.text(0.5, 0.8, f'Mean Score: {mean_score:.1f}/5',
                transform=ax.transAxes, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_wergonomics_summary(self, ax: plt.Axes, results: Dict) -> None:
        """Plot Wergonomics summary on given axes."""
        action_levels = results.get('action_levels', {})
        risk_zones = results.get('risk_zones', {})
        
        compliant = action_levels.get('compliant', True)
        violations = len(action_levels.get('violations', []))
        warnings = len(action_levels.get('warnings', []))
        
        # Count risk zones
        red_zones = sum(1 for z in risk_zones.values() if z == 'red')
        orange_zones = sum(1 for z in risk_zones.values() if z == 'orange')
        yellow_zones = sum(1 for z in risk_zones.values() if z == 'yellow')
        green_zones = sum(1 for z in risk_zones.values() if z == 'green')
        
        # Create stacked bar for risk zones
        categories = ['Risk Zones']
        
        bottom = 0
        if red_zones > 0:
            ax.bar(categories, [red_zones], bottom=bottom, color=self.colors['WERGONOMICS']['red'], 
                  label=f'🔴 Critical ({red_zones})', alpha=0.8)
            bottom += red_zones
        if orange_zones > 0:
            ax.bar(categories, [orange_zones], bottom=bottom, color=self.colors['WERGONOMICS']['orange'],
                  label=f'🟠 Warning ({orange_zones})', alpha=0.8)
            bottom += orange_zones
        if yellow_zones > 0:
            ax.bar(categories, [yellow_zones], bottom=bottom, color=self.colors['WERGONOMICS']['yellow'],
                  label=f'🟡 Caution ({yellow_zones})', alpha=0.8)
            bottom += yellow_zones
        if green_zones > 0:
            ax.bar(categories, [green_zones], bottom=bottom, color=self.colors['WERGONOMICS']['green'],
                  label=f'🟢 OK ({green_zones})', alpha=0.8)
        
        # Add compliance status text
        status_text = '✓ COMPLIANT' if compliant else '⚠️ NON-COMPLIANT'
        status_color = 'green' if compliant else 'red'
        
        ax.text(0.5, 0.95, status_text, transform=ax.transAxes,
               ha='center', fontsize=11, fontweight='bold', color=status_color)
        
        # Add violations/warnings count
        if violations > 0 or warnings > 0:
            ax.text(0.5, 0.85, f'Issues: {violations} violations, {warnings} warnings',
                   transform=ax.transAxes, ha='center', fontsize=9, color='red')
        
        ax.set_ylabel('Body Regions')
        ax.legend(loc='lower right', fontsize=7)
        ax.set_ylim(0, max(len(risk_zones), 1) * 1.1)