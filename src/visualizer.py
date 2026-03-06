"""
Visualization module for AutoPostureCV.
Creates comprehensive plots and charts from ergonomic analysis results.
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

        plt.style.use(self.style)
        logger.info(f"ResultVisualizer initialized with style: {self.style}")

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
        p50_values = []
        p90_values = []
        p95_values = []

        for joint, joint_stats in stats.items():
            joints.append(joint.replace('_', ' ').title())
            p50_values.append(joint_stats.get('p50', 0))
            p90_values.append(joint_stats.get('p90', 0))
            p95_values.append(joint_stats.get('p95', 0))

        if not joints:
            return saved_files

        # Create plot
        fig, ax = plt.subplots(figsize=(12, max(6, len(joints) * 0.4)))
        x = np.arange(len(joints))
        width = 0.25

        ax.barh(x - width, p50_values, width, label='P50 (Median)',
                color='blue', alpha=0.7)
        ax.barh(x, p90_values, width, label='P90',
                color='orange', alpha=0.7)
        ax.barh(x + width, p95_values, width, label='P95',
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

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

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
                axes[1, 0].hist(scores, bins=5, range=(1, 6),
                                color='salmon', edgecolor='black', alpha=0.7)
                axes[1, 0].set_xlabel('RAMP Score')
                axes[1, 0].set_ylabel('Frequency')
                axes[1, 0].set_title(f'RAMP Score Distribution\nMean: {ramp.get("mean_score", 0):.2f}')
                axes[1, 0].grid(True, alpha=0.3)

        # Overall risk
        if 'overall_risk_score' in results:
            risk = results['overall_risk_score']
            colors = ['green' if risk < 0.2 else 'yellow' if risk < 0.4
            else 'orange' if risk < 0.6 else 'red']

            axes[1, 1].bar(['Overall Risk'], [risk], color=colors)
            axes[1, 1].set_ylim([0, 1])
            axes[1, 1].set_ylabel('Risk Score (0-1)')
            axes[1, 1].set_title(f'Overall Risk Score: {risk:.3f}')
            axes[1, 1].grid(True, alpha=0.3, axis='y')

            # Add threshold lines
            for thresh, color in [(0.2, 'green'), (0.4, 'orange'), (0.6, 'red')]:
                axes[1, 1].axhline(y=thresh, color=color, linestyle='--', alpha=0.5)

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

                # Add threshold lines
                for thresh in [20, 30, 45, 60]:
                    axes[i].axhline(y=thresh, color='gray', linestyle='--', alpha=0.3)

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
        fig = plt.figure(figsize=(16, 12), constrained_layout=True)

        # Create grid for subplots with constrained_layout
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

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

        # 4. Posture classification (middle left)
        ax4 = fig.add_subplot(gs[1, 0])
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
                ax4.pie(percentages, labels=categories, colors=colors_list,
                        autopct='%1.1f%%', startangle=90)
                ax4.set_title('Posture Classification')

        # 5. Top 5 joints by P95 angle (middle middle)
        ax5 = fig.add_subplot(gs[1, 1])
        if 'risk_summary' in results:
            joints_data = []
            for joint, summary in results['risk_summary'].items():
                if joint != 'overall' and 'p95_angle' in summary:
                    joints_data.append((joint.replace('_', ' ').title(),
                                        summary['p95_angle']))

            if joints_data:
                joints_data.sort(key=lambda x: x[1], reverse=True)
                top_joints = joints_data[:5]
                joints = [j[0] for j in top_joints]
                angles = [j[1] for j in top_joints]

                colors_bar = ['red' if a > 60 else 'orange' if a > 45
                else 'yellow' if a > 20 else 'green' for a in angles]

                y_pos = np.arange(len(joints))
                ax5.barh(y_pos, angles, color=colors_bar)
                ax5.set_yticks(y_pos)
                ax5.set_yticklabels(joints)
                ax5.set_xlabel('P95 Angle (degrees)')
                ax5.set_title('Top 5 Joints by P95 Angle')
                ax5.axvline(x=45, color='red', linestyle='--', alpha=0.5, label='High Risk')
                ax5.axvline(x=20, color='orange', linestyle='--', alpha=0.5, label='Moderate')
                ax5.legend()

        # 6. RAMP distribution (middle right)
        ax6 = fig.add_subplot(gs[1, 2])
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            if 'time_by_risk_level' in ramp:
                time_by_risk = ramp['time_by_risk_level']
                labels = ['Acceptable', 'Low', 'Medium', 'High', 'Very High']
                values = [time_by_risk.get('acceptable', 0) * 100,
                          time_by_risk.get('low_risk', 0) * 100,
                          time_by_risk.get('medium_risk', 0) * 100,
                          time_by_risk.get('high_risk', 0) * 100,
                          time_by_risk.get('very_high_risk', 0) * 100]

                colors_ramp = ['green', 'yellow', 'orange', 'red', 'darkred']
                ax6.bar(labels, values, color=colors_ramp)
                ax6.set_xlabel('Risk Level')
                ax6.set_ylabel('Time (%)')
                ax6.set_title('RAMP Time Distribution')
                ax6.tick_params(axis='x', rotation=45)

        # 7. Movement speed (bottom left)
        ax7 = fig.add_subplot(gs[2, 0])
        if 'movement_analysis' in results:
            movement = results['movement_analysis']
            if 'velocity_stats' in movement:
                joints_vel = []
                mean_vels = []
                for joint, stats in list(movement['velocity_stats'].items())[:5]:
                    joints_vel.append(joint.replace('_', ' ').title())
                    mean_vels.append(stats.get('mean_velocity', 0))

                if joints_vel:
                    ax7.bar(joints_vel, mean_vels, color='purple', alpha=0.7)
                    ax7.set_xlabel('Joint')
                    ax7.set_ylabel('Mean Velocity (°/s)')
                    ax7.set_title('Movement Speeds')
                    ax7.tick_params(axis='x', rotation=45)

        # 8. Recommendations summary (bottom middle)
        ax8 = fig.add_subplot(gs[2, 1])
        if 'recommendations' in results:
            recs = results['recommendations'][:5]
            y_pos = np.arange(len(recs))
            ax8.barh(y_pos, [1] * len(recs), color='lightblue')
            ax8.set_yticks(y_pos)
            ax8.set_yticklabels([f"{i + 1}" for i in range(len(recs))])
            ax8.set_xlim([0, 1])
            ax8.set_xticks([])
            ax8.set_title('Top Recommendations')
            for i, rec in enumerate(recs[:5]):
                ax8.text(0.5, i, rec[:50] + '...', ha='center', va='center',
                         fontsize=8, wrap=True)

        # 9. Metadata (bottom right)
        ax9 = fig.add_subplot(gs[2, 2])
        ax9.axis('off')
        if 'metadata' in results:
            meta = results['metadata']
            text = f"Analysis Summary\n"
            text += f"Frames: {meta.get('num_frames', 0)}\n"
            text += f"Duration: {meta.get('duration_seconds', 0):.1f}s\n"
            text += f"Joints: {len(meta.get('analyzed_joints', []))}\n"
            if 'rula_enabled' in meta:
                text += f"RULA: {'Yes' if meta['rula_enabled'] else 'No'}\n"
            if 'reba_enabled' in meta:
                text += f"REBA: {'Yes' if meta['reba_enabled'] else 'No'}\n"
            if 'ramp_enabled' in meta:
                text += f"RAMP: {'Yes' if meta['ramp_enabled'] else 'No'}\n"

            ax9.text(0.1, 0.9, text, transform=ax9.transAxes,
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('Ergonomic Analysis Summary', fontsize=16, y=0.98)

        # REMOVE OR COMMENT OUT tight_layout
        # plt.tight_layout()  # <- This line causes the warning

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
        cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)

        # Add frame number
        cv2.putText(overlay, f"Frame: {frame_idx}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Add key angles
        y_pos = 65
        key_joints = ['neck', 'trunk', 'left_elbow', 'right_elbow',
                      'left_knee', 'right_knee']

        for joint in key_joints:
            if joint in angles:
                angle = angles[joint]

                # Color code based on angle
                if angle < 20:
                    color = (0, 255, 0)  # Green
                elif angle < 45:
                    color = (0, 255, 255)  # Yellow
                elif angle < 60:
                    color = (0, 165, 255)  # Orange
                else:
                    color = (0, 0, 255)  # Red

                cv2.putText(overlay, f"{joint.replace('_', ' ').title()}: {angle:.1f}°",
                            (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                y_pos += 25

        # Blend overlay
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        return frame