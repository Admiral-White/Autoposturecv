#!/usr/bin/env python3
"""
Visualization script for AutoPostureCV analysis results
Generates publication-ready figures and annotated videos
"""

import argparse
import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.visualizer import ResultVisualizer
from src.utils import load_config, setup_logging
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import cv2


def main():
    parser = argparse.ArgumentParser(
        description='Generate visualizations from AutoPostureCV analysis results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate all visualizations
  python 06_visualize_results.py --data results/analysis.json --output figures/

  # Create annotated video
  python 06_visualize_results.py --data results/analysis.json --video input.mp4 --output visualizations/

  # Generate specific plot types
  python 06_visualize_results.py --data results/analysis.json --output figures/ --plots percentiles time_proportions

  # Generate interactive HTML report
  python 06_visualize_results.py --data results/analysis.json --output report/ --format html
        """
    )

    parser.add_argument('--data', type=str, required=True,
                        help='Input JSON file with analysis results or directory with results')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for visualizations')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file path')
    parser.add_argument('--video', type=str, default=None,
                        help='Original video file for annotation (optional)')
    parser.add_argument('--angles', type=str, default=None,
                        help='CSV file with angle data (optional, for time series plots)')
    parser.add_argument('--plots', type=str, nargs='+', default=['all'],
                        choices=['percentiles', 'time_proportions', 'movement',
                                 'risk', 'summary', 'time_series', 'all'],
                        help='Types of plots to generate')
    parser.add_argument('--format', type=str, default='png',
                        choices=['png', 'pdf', 'svg', 'html', 'all'],
                        help='Output format for visualizations')
    parser.add_argument('--dpi', type=int, default=300,
                        help='DPI for output images (default: 300)')
    parser.add_argument('--style', type=str, default='publication',
                        choices=['publication', 'presentation', 'web', 'simple'],
                        help='Plotting style')
    parser.add_argument('--interactive', action='store_true',
                        help='Generate interactive HTML plots')

    args = parser.parse_args()
    logger = setup_logging()

    # Load configuration
    config = load_config(args.config)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize visualizer
    visualizer = ResultVisualizer(config)

    # Load analysis results
    analysis_results = load_analysis_results(args.data)

    if not analysis_results:
        logger.error("No analysis results loaded. Exiting.")
        sys.exit(1)

    logger.info(f"Loaded analysis results for {analysis_results.get('metadata', {}).get('task_type', 'unknown')} task")

    # Set plotting style
    set_plotting_style(args.style)

    # Generate requested plots
    plot_types = args.plots
    if 'all' in plot_types:
        plot_types = ['percentiles', 'time_proportions', 'movement', 'risk', 'summary', 'time_series']

    # Generate visualizations
    logger.info(f"Generating visualizations: {', '.join(plot_types)}")

    if 'percentiles' in plot_types:
        generate_percentile_plots(visualizer, analysis_results, output_dir, args.dpi, args.format)

    if 'time_proportions' in plot_types:
        generate_time_proportion_plots(visualizer, analysis_results, output_dir, args.dpi, args.format)

    if 'movement' in plot_types:
        generate_movement_plots(visualizer, analysis_results, output_dir, args.dpi, args.format)

    if 'risk' in plot_types:
        generate_risk_plots(visualizer, analysis_results, output_dir, args.dpi, args.format)

    if 'summary' in plot_types:
        generate_summary_plot(visualizer, analysis_results, output_dir, args.dpi, args.format)

    if 'time_series' in plot_types and args.angles:
        generate_time_series_plots(analysis_results, args.angles, output_dir, args.dpi, args.format)

    # Generate annotated video if requested
    if args.video and Path(args.video).exists():
        generate_annotated_video(visualizer, analysis_results, args.video, args.angles, output_dir)

    # Generate interactive report if requested
    if args.interactive or args.format == 'html':
        generate_interactive_report(analysis_results, args.angles, output_dir)

    logger.info(f"Visualizations saved to {output_dir}")

    # Print summary
    print_visualization_summary(output_dir)


def load_analysis_results(data_path: str) -> Dict:
    """Load analysis results from JSON file or directory"""
    path = Path(data_path)

    if path.is_dir():
        # Look for analysis_results.json in directory
        json_file = path / 'analysis_results.json'
        if json_file.exists():
            with open(json_file, 'r') as f:
                return json.load(f)

        # Look for any JSON file in directory
        json_files = list(path.glob('*.json'))
        if json_files:
            with open(json_files[0], 'r') as f:
                return json.load(f)
    else:
        # Single JSON file
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)

    return {}


def set_plotting_style(style: str):
    """Set matplotlib plotting style"""
    if style == 'publication':
        plt.style.use('seaborn-v0_8-paper')
        sns.set_context("paper", font_scale=1.2)
        plt.rcParams.update({
            'font.size': 11,
            'axes.titlesize': 12,
            'axes.labelsize': 11,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 14,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,
            'figure.constrained_layout.use': True
        })
    elif style == 'presentation':
        plt.style.use('seaborn-v0_8-talk')
        sns.set_context("talk")
    elif style == 'web':
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_context("notebook")
    else:  # simple
        plt.style.use('default')


def generate_percentile_plots(visualizer: ResultVisualizer,
                              analysis_results: Dict,
                              output_dir: Path,
                              dpi: int,
                              format: str):
    """Generate percentile analysis plots"""
    from src.visualizer import ResultVisualizer

    # Create percentile plots using visualizer
    visualizer._plot_percentiles(
        analysis_results.get('percentiles', {}),
        str(output_dir)
    )

    # Additional custom percentile visualization
    create_joint_percentile_heatmap(analysis_results, output_dir, dpi, format)


def generate_time_proportion_plots(visualizer: ResultVisualizer,
                                   analysis_results: Dict,
                                   output_dir: Path,
                                   dpi: int,
                                   format: str):
    """Generate time proportion analysis plots"""
    from src.visualizer import ResultVisualizer

    # Create time proportion plots using visualizer
    visualizer._plot_time_proportions(
        analysis_results.get('time_proportions', {}),
        str(output_dir)
    )

    # Additional custom visualization
    create_time_proportion_comparison(analysis_results, output_dir, dpi, format)


def generate_movement_plots(visualizer: ResultVisualizer,
                            analysis_results: Dict,
                            output_dir: Path,
                            dpi: int,
                            format: str):
    """Generate movement analysis plots"""
    from src.visualizer import ResultVisualizer

    # Create movement plots using visualizer
    visualizer._plot_movement_speeds(
        analysis_results.get('movement_characteristics', {}),
        str(output_dir)
    )

    # Additional custom visualization
    create_movement_pattern_plot(analysis_results, output_dir, dpi, format)


def generate_risk_plots(visualizer: ResultVisualizer,
                        analysis_results: Dict,
                        output_dir: Path,
                        dpi: int,
                        format: str):
    """Generate risk assessment plots"""
    from src.visualizer import ResultVisualizer

    # Create risk plots using visualizer
    visualizer._plot_risk_assessment(
        analysis_results.get('risk_assessment', {}),
        str(output_dir)
    )

    # Additional custom visualization
    create_risk_timeline_plot(analysis_results, output_dir, dpi, format)


def generate_summary_plot(visualizer: ResultVisualizer,
                          analysis_results: Dict,
                          output_dir: Path,
                          dpi: int,
                          format: str):
    """Generate comprehensive summary plot"""
    from src.visualizer import ResultVisualizer

    # Create summary plot using visualizer
    visualizer._create_combined_summary(analysis_results, str(output_dir))

    # Additional custom summary
    create_detailed_summary_dashboard(analysis_results, output_dir, dpi, format)


def generate_time_series_plots(analysis_results: Dict,
                               angles_path: str,
                               output_dir: Path,
                               dpi: int,
                               format: str):
    """Generate time series plots from angle data"""
    if not angles_path or not Path(angles_path).exists():
        logger = setup_logging()
        logger.warning("Angle data file not provided or not found. Skipping time series plots.")
        return

    # Load angle data
    angles_df = pd.read_csv(angles_path)

    # Create time series plots
    create_joint_angle_timeline(angles_df, output_dir, dpi, format)
    create_posture_transition_plot(angles_df, output_dir, dpi, format)
    create_velocity_distribution_plot(angles_df, output_dir, dpi, format)


def generate_annotated_video(visualizer: ResultVisualizer,
                             analysis_results: Dict,
                             video_path: str,
                             angles_path: Optional[str],
                             output_dir: Path):
    """Generate annotated video with pose overlay"""
    logger = setup_logging()

    # Load angle data if provided
    angles_df = None
    if angles_path and Path(angles_path).exists():
        angles_df = pd.read_csv(angles_path)
    else:
        # Try to find angles.csv in same directory as analysis results
        data_dir = Path(analysis_results.get('metadata', {}).get('analysis_directory', '.'))
        angles_file = data_dir / 'angles.csv'
        if angles_file.exists():
            angles_df = pd.read_csv(angles_file)
        else:
            logger.warning("Angle data not found. Annotated video will not include angle overlays.")

    # Generate annotated video
    output_video = output_dir / 'annotated_video.mp4'

    try:
        visualizer.create_annotated_video(
            video_path,
            angles_df if angles_df is not None else pd.DataFrame(),
            str(output_video)
        )
        logger.info(f"Annotated video saved to {output_video}")
    except Exception as e:
        logger.error(f"Failed to create annotated video: {str(e)}")


def generate_interactive_report(analysis_results: Dict,
                                angles_path: Optional[str],
                                output_dir: Path):
    """Generate interactive HTML report"""
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from plotly.subplots import make_subplots

        # Create interactive dashboard
        create_interactive_dashboard(analysis_results, angles_path, output_dir)

        # Create individual interactive plots
        create_interactive_percentile_plot(analysis_results, output_dir)
        create_interactive_time_proportion_plot(analysis_results, output_dir)

        logger = setup_logging()
        logger.info(f"Interactive report generated in {output_dir}")
    except ImportError:
        logger = setup_logging()
        logger.warning("Plotly not installed. Skipping interactive report generation.")


def create_joint_percentile_heatmap(analysis_results: Dict, output_dir: Path, dpi: int, format: str):
    """Create heatmap of percentiles across joints"""
    percentiles = analysis_results.get('percentiles', {})

    if not percentiles:
        return

    # Extract data for heatmap
    joints = []
    p50_values = []
    p90_values = []

    for key, values in percentiles.items():
        if 'p50' in values and 'p90' in values:
            joints.append(key.replace('_percentiles', '').replace('_', ' ').title())
            p50_values.append(values['p50'])
            p90_values.append(values['p90'])

    if not joints:
        return

    # Create heatmap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    # P50 heatmap
    im1 = ax1.imshow([p50_values], cmap='YlOrRd', aspect='auto')
    ax1.set_title('50th Percentile (Median) Angles')
    ax1.set_yticks([0])
    ax1.set_yticklabels(['P50'])
    ax1.set_xticks(range(len(joints)))
    ax1.set_xticklabels(joints, rotation=45, ha='right')

    # Add values to heatmap
    for i, val in enumerate(p50_values):
        ax1.text(i, 0, f'{val:.1f}°', ha='center', va='center',
                 color='white' if val > max(p50_values) / 2 else 'black')

    # P90 heatmap
    im2 = ax2.imshow([p90_values], cmap='YlOrRd', aspect='auto')
    ax2.set_title('90th Percentile Angles')
    ax2.set_yticks([0])
    ax2.set_yticklabels(['P90'])
    ax2.set_xticks(range(len(joints)))
    ax2.set_xticklabels(joints, rotation=45, ha='right')

    # Add values to heatmap
    for i, val in enumerate(p90_values):
        ax2.text(i, 0, f'{val:.1f}°', ha='center', va='center',
                 color='white' if val > max(p90_values) / 2 else 'black')

    plt.colorbar(im1, ax=ax1, label='Angle (degrees)')
    plt.colorbar(im2, ax=ax2, label='Angle (degrees)')

    plt.suptitle('Joint Angle Percentiles Heatmap')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'percentile_heatmap.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_time_proportion_comparison(analysis_results: Dict, output_dir: Path, dpi: int, format: str):
    """Create comparison of time proportions across thresholds"""
    time_props = analysis_results.get('time_proportions', {})

    if not time_props:
        return

    # Extract data
    joints = []
    thresholds = ['>20deg', '>30deg', '>45deg', '>60deg']
    data_matrix = []

    for joint, joint_data in time_props.items():
        if 'time_proportions' in joint_data:
            joints.append(joint.replace('_', ' ').title())
            row = []
            for threshold in thresholds:
                if threshold in joint_data['time_proportions']:
                    row.append(joint_data['time_proportions'][threshold]['percentage'])
                else:
                    row.append(0)
            data_matrix.append(row)

    if not joints:
        return

    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(joints))
    width = 0.2

    for i, threshold in enumerate(thresholds):
        values = [row[i] for row in data_matrix]
        ax.bar(x + (i - 1.5) * width, values, width, label=threshold)

    ax.set_xlabel('Joint')
    ax.set_ylabel('Percentage of Time (%)')
    ax.set_title('Time Proportions Across Thresholds')
    ax.set_xticks(x)
    ax.set_xticklabels(joints, rotation=45, ha='right')
    ax.legend(title='Threshold')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for i, joint_values in enumerate(data_matrix):
        for j, value in enumerate(joint_values):
            if value > 5:  # Only label significant values
                ax.text(i + (j - 1.5) * width, value + 1, f'{value:.1f}%',
                        ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'time_proportion_comparison.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_movement_pattern_plot(analysis_results: Dict, output_dir: Path, dpi: int, format: str):
    """Create movement pattern visualization"""
    movement = analysis_results.get('movement_characteristics', {})

    if not movement:
        return

    # Extract data
    joints = []
    mean_speeds = []
    p90_speeds = []
    static_times = []

    for joint, stats in movement.items():
        joints.append(joint.title())
        mean_speeds.append(stats.get('mean_speed', 0))
        p90_speeds.append(stats.get('p90_speed', 0))
        static_times.append(stats.get('time_static', 0) * 100)

    # Create radar chart
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Bar chart of speeds
    ax1 = axes[0, 0]
    x = np.arange(len(joints))
    width = 0.35
    ax1.bar(x - width / 2, mean_speeds, width, label='Mean Speed', color='skyblue')
    ax1.bar(x + width / 2, p90_speeds, width, label='90th Percentile', color='lightcoral')
    ax1.set_xlabel('Joint')
    ax1.set_ylabel('Speed (degrees/second)')
    ax1.set_title('Movement Speeds')
    ax1.set_xticks(x)
    ax1.set_xticklabels(joints, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Pie chart of movement vs static time
    ax2 = axes[0, 1]
    avg_static = np.mean(static_times)
    sizes = [avg_static, 100 - avg_static]
    labels = ['Static (<5°/s)', 'Moving (≥5°/s)']
    colors = ['lightgray', 'lightgreen']
    ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Average Movement Distribution')

    # Scatter plot: Speed vs Static Time
    ax3 = axes[1, 0]
    scatter = ax3.scatter(mean_speeds, static_times, s=100, c=p90_speeds,
                          cmap='viridis', alpha=0.7, edgecolors='black')

    # Add joint labels
    for i, joint in enumerate(joints):
        ax3.annotate(joint, (mean_speeds[i], static_times[i]),
                     xytext=(5, 5), textcoords='offset points', fontsize=8)

    ax3.set_xlabel('Mean Speed (degrees/second)')
    ax3.set_ylabel('Time Static (%)')
    ax3.set_title('Movement Patterns by Joint')
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax3, label='P90 Speed (degrees/second)')

    # Histogram of movement speeds
    ax4 = axes[1, 1]
    all_speeds = mean_speeds + p90_speeds
    speed_types = ['Mean'] * len(mean_speeds) + ['P90'] * len(p90_speeds)

    import pandas as pd
    speed_df = pd.DataFrame({'Speed': all_speeds, 'Type': speed_types})

    import seaborn as sns
    sns.histplot(data=speed_df, x='Speed', hue='Type', multiple='dodge',
                 bins=10, ax=ax4, kde=True)
    ax4.set_xlabel('Speed (degrees/second)')
    ax4.set_ylabel('Count')
    ax4.set_title('Distribution of Movement Speeds')
    ax4.grid(True, alpha=0.3)

    plt.suptitle('Movement Pattern Analysis')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'movement_pattern_analysis.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_risk_timeline_plot(analysis_results: Dict, output_dir: Path, dpi: int, format: str):
    """Create risk assessment timeline visualization"""
    rula = analysis_results.get('rula_analysis', {})
    reba = analysis_results.get('reba_analysis', {})

    if not rula or not reba:
        return

    # Create timeline comparison
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # RULA timeline
    ax1 = axes[0]
    if 'scores' in rula:
        scores = rula['scores']
        time_points = np.arange(len(scores)) / 30  # Assuming 30 FPS

        # Plot scores with color coding
        colors = []
        for score in scores:
            if score <= 3:
                colors.append('green')
            elif score <= 5:
                colors.append('orange')
            else:
                colors.append('red')

        ax1.scatter(time_points, scores, c=colors, alpha=0.6, s=20)
        ax1.axhline(y=3, color='green', linestyle='--', alpha=0.5, label='Acceptable')
        ax1.axhline(y=5, color='orange', linestyle='--', alpha=0.5, label='Investigation')
        ax1.axhline(y=rula.get('mean_score', 0), color='blue', linestyle='-',
                    linewidth=2, label=f"Mean: {rula.get('mean_score', 0):.2f}")

        ax1.set_ylabel('RULA Score')
        ax1.set_title('RULA Score Timeline')
        ax1.set_ylim([0.5, 7.5])
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # REBA timeline
    ax2 = axes[1]
    if 'scores' in reba:
        scores = reba['scores']
        time_points = np.arange(len(scores)) / 30  # Assuming 30 FPS

        # Plot scores with color coding
        colors = []
        for score in scores:
            if score <= 3:
                colors.append('green')
            elif score <= 7:
                colors.append('yellow')
            elif score <= 10:
                colors.append('orange')
            else:
                colors.append('red')

        ax2.scatter(time_points, scores, c=colors, alpha=0.6, s=20)
        ax2.axhline(y=3, color='green', linestyle='--', alpha=0.5, label='Negligible')
        ax2.axhline(y=7, color='yellow', linestyle='--', alpha=0.5, label='Medium')
        ax2.axhline(y=10, color='orange', linestyle='--', alpha=0.5, label='High')
        ax2.axhline(y=reba.get('mean_score', 0), color='blue', linestyle='-',
                    linewidth=2, label=f"Mean: {reba.get('mean_score', 0):.2f}")

        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('REBA Score')
        ax2.set_title('REBA Score Timeline')
        ax2.set_ylim([0.5, 12.5])
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.suptitle('Ergonomic Risk Assessment Timeline')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'risk_assessment_timeline.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_detailed_summary_dashboard(analysis_results: Dict, output_dir: Path, dpi: int, format: str):
    """Create detailed summary dashboard"""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Get data
    metadata = analysis_results.get('metadata', {})
    percentiles = analysis_results.get('percentiles', {})
    time_props = analysis_results.get('time_proportions', {})
    movement = analysis_results.get('movement_characteristics', {})
    rula = analysis_results.get('rula_analysis', {})
    reba = analysis_results.get('reba_analysis', {})

    # 1. Title and metadata
    ax1 = fig.add_subplot(gs[0, :])
    ax1.axis('off')

    title_text = f"AutoPostureCV Analysis Summary\n"
    title_text += f"Task: {metadata.get('task_type', 'Unknown')} | "
    title_text += f"Duration: {metadata.get('duration_seconds', 0):.1f}s | "
    title_text += f"Frames: {metadata.get('total_frames', 0)}\n"
    title_text += f"Analysis Date: {metadata.get('analysis_timestamp', 'N/A')}"

    ax1.text(0.5, 0.5, title_text, ha='center', va='center',
             fontsize=14, fontweight='bold', transform=ax1.transAxes)

    # 2. Key metrics
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis('off')

    metrics_text = "KEY METRICS\n\n"

    # Add percentile metrics
    if 'neck_angle_percentiles' in percentiles:
        p50 = percentiles['neck_angle_percentiles'].get('p50', 0)
        p90 = percentiles['neck_angle_percentiles'].get('p90', 0)
        metrics_text += f"Neck Angle:\n  P50: {p50:.1f}°\n  P90: {p90:.1f}°\n\n"

    if 'trunk_flexion_percentiles' in percentiles:
        p50 = percentiles['trunk_flexion_percentiles'].get('p50', 0)
        p90 = percentiles['trunk_flexion_percentiles'].get('p90', 0)
        metrics_text += f"Trunk Flexion:\n  P50: {p50:.1f}°\n  P90: {p90:.1f}°\n\n"

    ax2.text(0.05, 0.95, metrics_text, ha='left', va='top',
             transform=ax2.transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    # 3. Time proportions
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis('off')

    time_text = "TIME PROPORTIONS\n\n"

    if 'trunk_flexion' in time_props and 'time_proportions' in time_props['trunk_flexion']:
        time_text += "Trunk Flexion:\n"
        for threshold, data in time_props['trunk_flexion']['time_proportions'].items():
            percentage = data.get('percentage', 0)
            time_text += f"  {threshold}: {percentage:.1f}%\n"

    ax3.text(0.05, 0.95, time_text, ha='left', va='top',
             transform=ax3.transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

    # 4. Risk assessment
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')

    risk_text = "RISK ASSESSMENT\n\n"

    if rula:
        risk_text += f"RULA:\n  Mean: {rula.get('mean_score', 0):.2f}\n"
        risk_text += f"  High Risk: {rula.get('time_changes_needed', 0) * 100:.1f}%\n\n"

    if reba:
        risk_text += f"REBA:\n  Mean: {reba.get('mean_score', 0):.2f}\n"
        if 'risk_level_distribution' in reba:
            risk_levels = reba['risk_level_distribution']
            risk_text += f"  High/V. High: "
            high_percent = risk_levels.get('high', {}).get('percentage', 0) + \
                           risk_levels.get('very_high', {}).get('percentage', 0)
            risk_text += f"{high_percent:.1f}%"

    ax4.text(0.05, 0.95, risk_text, ha='left', va='top',
             transform=ax4.transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

    # 5. Movement analysis
    ax5 = fig.add_subplot(gs[2, 0])
    if movement:
        joints = list(movement.keys())
        mean_speeds = [movement[j].get('mean_speed', 0) for j in joints]
        p90_speeds = [movement[j].get('p90_speed', 0) for j in joints]

        x = np.arange(len(joints))
        width = 0.35

        ax5.bar(x - width / 2, mean_speeds, width, label='Mean', color='skyblue')
        ax5.bar(x + width / 2, p90_speeds, width, label='P90', color='lightcoral')

        ax5.set_xlabel('Joint')
        ax5.set_ylabel('Speed (°/s)')
        ax5.set_title('Movement Speeds')
        ax5.set_xticks(x)
        ax5.set_xticklabels([j.title() for j in joints], rotation=45, ha='right')
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)

    # 6. Risk level pie chart
    ax6 = fig.add_subplot(gs[2, 1])
    if reba and 'risk_level_distribution' in reba:
        risk_levels = reba['risk_level_distribution']
        labels = []
        sizes = []
        colors = []

        for level, color in [('negligible', 'green'), ('low', 'lightgreen'),
                             ('medium', 'yellow'), ('high', 'orange'), ('very_high', 'red')]:
            if level in risk_levels:
                labels.append(level.title())
                sizes.append(risk_levels[level]['percentage'])
                colors.append(color)

        if sizes:
            wedges, texts, autotexts = ax6.pie(sizes, labels=labels, colors=colors,
                                               autopct='%1.1f%%', startangle=90)
            ax6.set_title('REBA Risk Distribution')

            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')

    # 7. Recommendations
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')

    from src.ergonomics import ErgonomicAnalyzer
    config = {'analysis': {'percentile_levels': [50, 90]}}
    ergo_analyzer = ErgonomicAnalyzer(config)
    recommendations = ergo_analyzer.generate_recommendations(analysis_results)

    rec_text = "RECOMMENDATIONS\n\n"
    for i, rec in enumerate(recommendations[:3], 1):
        rec_text += f"{i}. {rec}\n"

    if len(recommendations) > 3:
        rec_text += f"\n... and {len(recommendations) - 3} more"

    ax7.text(0.05, 0.95, rec_text, ha='left', va='top',
             transform=ax7.transAxes, fontsize=8,
             bbox=dict(boxstyle='round', facecolor='lightgoldenrodyellow', alpha=0.8))

    plt.suptitle('AutoPostureCV Detailed Analysis Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'detailed_summary_dashboard.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_joint_angle_timeline(angles_df: pd.DataFrame, output_dir: Path, dpi: int, format: str):
    """Create timeline plot of joint angles"""
    if angles_df.empty:
        return

    # Select key angles for plotting
    key_angles = ['neck_angle', 'trunk_flexion', 'upper_arms_angle']

    # Filter to existing columns
    plot_angles = [angle for angle in key_angles if angle in angles_df.columns]

    if not plot_angles:
        return

    # Create timeline plot
    fig, axes = plt.subplots(len(plot_angles), 1, figsize=(12, 3 * len(plot_angles)), sharex=True)

    if len(plot_angles) == 1:
        axes = [axes]

    for idx, angle in enumerate(plot_angles):
        ax = axes[idx]

        # Plot angle over time
        if 'timestamp' in angles_df.columns:
            time = angles_df['timestamp']
        else:
            time = angles_df.index / 30  # Assume 30 FPS

        values = angles_df[angle]

        # Plot with color based on thresholds
        colors = []
        for val in values:
            if val <= 20:
                colors.append('green')
            elif val <= 45:
                colors.append('yellow')
            elif val <= 60:
                colors.append('orange')
            else:
                colors.append('red')

        ax.scatter(time, values, c=colors, s=10, alpha=0.6)

        # Add threshold lines
        ax.axhline(y=20, color='green', linestyle='--', alpha=0.5, label='20°')
        ax.axhline(y=45, color='orange', linestyle='--', alpha=0.5, label='45°')
        ax.axhline(y=60, color='red', linestyle='--', alpha=0.5, label='60°')

        # Add moving average
        if len(values) > 10:
            window = min(30, len(values) // 10)
            moving_avg = values.rolling(window=window, center=True).mean()
            ax.plot(time, moving_avg, 'b-', linewidth=2, label=f'{window}-frame MA')

        ax.set_ylabel(f'{angle.replace("_", " ").title()} (°)')
        ax.set_title(f'{angle.replace("_", " ").title()} Timeline')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time (seconds)')
    plt.suptitle('Joint Angle Time Series')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'joint_angle_timeline.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_posture_transition_plot(angles_df: pd.DataFrame, output_dir: Path, dpi: int, format: str):
    """Create posture transition visualization"""
    if angles_df.empty or 'trunk_flexion' not in angles_df.columns:
        return

    # Classify postures based on trunk flexion
    postures = []
    for angle in angles_df['trunk_flexion']:
        if angle <= 20:
            postures.append('Neutral')
        elif angle <= 45:
            postures.append('Moderate')
        elif angle <= 60:
            postures.append('High')
        else:
            postures.append('Extreme')

    # Create transition matrix
    posture_types = ['Neutral', 'Moderate', 'High', 'Extreme']
    transition_matrix = np.zeros((len(posture_types), len(posture_types)))

    for i in range(len(postures) - 1):
        current = posture_types.index(postures[i])
        next_ = posture_types.index(postures[i + 1])
        transition_matrix[current, next_] += 1

    # Normalize by row
    row_sums = transition_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    transition_matrix_norm = transition_matrix / row_sums

    # Create transition plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Heatmap of transition matrix
    im = ax1.imshow(transition_matrix_norm, cmap='YlOrRd')
    ax1.set_title('Posture Transition Probabilities')
    ax1.set_xticks(range(len(posture_types)))
    ax1.set_yticks(range(len(posture_types)))
    ax1.set_xticklabels(posture_types)
    ax1.set_yticklabels(posture_types)
    ax1.set_xlabel('Next Posture')
    ax1.set_ylabel('Current Posture')

    # Add values to heatmap
    for i in range(len(posture_types)):
        for j in range(len(posture_types)):
            value = transition_matrix_norm[i, j]
            if value > 0:
                ax1.text(j, i, f'{value:.2f}', ha='center', va='center',
                         color='white' if value > 0.5 else 'black')

    plt.colorbar(im, ax=ax1, label='Probability')

    # Bar chart of posture durations
    posture_counts = [postures.count(p) for p in posture_types]
    total_frames = len(postures)
    posture_percentages = [count / total_frames * 100 for count in posture_counts]

    bars = ax2.bar(posture_types, posture_percentages,
                   color=['green', 'yellow', 'orange', 'red'])
    ax2.set_title('Posture Distribution')
    ax2.set_xlabel('Posture Type')
    ax2.set_ylabel('Percentage of Time (%)')
    ax2.set_ylim([0, max(posture_percentages) * 1.2])
    ax2.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, percentage in zip(bars, posture_percentages):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height + 1,
                 f'{percentage:.1f}%', ha='center', va='bottom')

    plt.suptitle('Posture Transition Analysis')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'posture_transition_analysis.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_velocity_distribution_plot(angles_df: pd.DataFrame, output_dir: Path, dpi: int, format: str):
    """Create velocity distribution plots"""
    # Find velocity columns
    velocity_cols = [col for col in angles_df.columns if 'velocity' in col]

    if not velocity_cols:
        return

    # Create distribution plots
    n_plots = len(velocity_cols)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))

    if n_plots == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, vel_col in enumerate(velocity_cols[:len(axes)]):
        ax = axes[idx]

        # Get absolute velocities
        velocities = np.abs(angles_df[vel_col].dropna())

        if len(velocities) > 0:
            # Plot histogram
            ax.hist(velocities, bins=30, alpha=0.7, edgecolor='black', color='skyblue')

            # Add vertical lines for percentiles
            percentiles = [50, 90, 95]
            colors = ['green', 'orange', 'red']

            for p, color in zip(percentiles, colors):
                if len(velocities) > 0:
                    percentile_val = np.percentile(velocities, p)
                    ax.axvline(x=percentile_val, color=color, linestyle='--',
                               linewidth=1.5, label=f'P{p}: {percentile_val:.1f}°/s')

            # Add thresholds
            ax.axvline(x=5, color='gray', linestyle=':', alpha=0.5, label='Static (5°/s)')
            ax.axvline(x=15, color='gray', linestyle=':', alpha=0.5, label='Fast (15°/s)')

            ax.set_xlabel('Absolute Velocity (degrees/second)')
            ax.set_ylabel('Frequency')
            ax.set_title(f'{vel_col.replace("_", " ").title()} Distribution')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(len(velocity_cols), len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Angular Velocity Distributions')
    plt.tight_layout()

    # Save figure
    output_file = output_dir / f'velocity_distributions.{format}'
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()


def create_interactive_dashboard(analysis_results: Dict, angles_path: Optional[str], output_dir: Path):
    """Create interactive HTML dashboard"""
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from plotly.subplots import make_subplots

        # Create dashboard with multiple tabs
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=('Percentile Analysis', 'Time Proportions', 'Risk Assessment',
                            'Movement Analysis', 'Posture Distribution', 'Velocity Analysis',
                            'Summary Metrics', 'Recommendations', 'Timeline'),
            specs=[[{'type': 'heatmap'}, {'type': 'bar'}, {'type': 'pie'}],
                   [{'type': 'scatter'}, {'type': 'bar'}, {'type': 'histogram'}],
                   [{'type': 'table'}, {'type': 'table'}, {'type': 'scatter'}]],
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )

        # Add percentile heatmap
        percentiles = analysis_results.get('percentiles', {})
        if percentiles:
            # Extract data for heatmap
            joints = []
            p50_values = []
            p90_values = []

            for key, values in percentiles.items():
                if 'p50' in values and 'p90' in values:
                    joints.append(key.replace('_percentiles', '').replace('_', ' ').title())
                    p50_values.append(values['p50'])
                    p90_values.append(values['p90'])

            if joints:
                fig.add_trace(
                    go.Heatmap(
                        z=[p50_values, p90_values],
                        x=joints,
                        y=['P50', 'P90'],
                        colorscale='YlOrRd',
                        showscale=True,
                        text=[[f'{v:.1f}°' for v in p50_values],
                              [f'{v:.1f}°' for v in p90_values]],
                        texttemplate='%{text}',
                        textfont={"size": 10}
                    ),
                    row=1, col=1
                )

        # Add time proportions bar chart
        time_props = analysis_results.get('time_proportions', {})
        if time_props and 'trunk_flexion' in time_props:
            trunk_data = time_props['trunk_flexion'].get('time_proportions', {})
            thresholds = []
            percentages = []

            for threshold, data in trunk_data.items():
                thresholds.append(threshold)
                percentages.append(data.get('percentage', 0))

            fig.add_trace(
                go.Bar(
                    x=thresholds,
                    y=percentages,
                    marker_color='lightcoral',
                    text=[f'{p:.1f}%' for p in percentages],
                    textposition='auto'
                ),
                row=1, col=2
            )

        # Add risk assessment pie chart
        reba = analysis_results.get('reba_analysis', {})
        if reba and 'risk_level_distribution' in reba:
            risk_data = reba['risk_level_distribution']
            labels = []
            values = []
            colors = []

            for level, color in [('negligible', 'green'), ('low', 'lightgreen'),
                                 ('medium', 'yellow'), ('high', 'orange'), ('very_high', 'red')]:
                if level in risk_data:
                    labels.append(level.title())
                    values.append(risk_data[level]['percentage'])
                    colors.append(color)

            fig.add_trace(
                go.Pie(
                    labels=labels,
                    values=values,
                    marker_colors=colors,
                    hole=0.3
                ),
                row=1, col=3
            )

        # Update layout
        fig.update_layout(
            title_text='AutoPostureCV Interactive Dashboard',
            height=1000,
            showlegend=False,
            template='plotly_white'
        )

        # Save interactive dashboard
        output_file = output_dir / 'interactive_dashboard.html'
        fig.write_html(str(output_file))

    except ImportError:
        logger = setup_logging()
        logger.warning("Plotly not available for interactive dashboard")


def create_interactive_percentile_plot(analysis_results: Dict, output_dir: Path):
    """Create interactive percentile plot"""
    try:
        import plotly.graph_objects as go

        percentiles = analysis_results.get('percentiles', {})

        if not percentiles:
            return

        # Create figure
        fig = go.Figure()

        # Add bars for each joint
        joints = []
        p50_values = []
        p90_values = []

        for key, values in percentiles.items():
            if 'p50' in values and 'p90' in values:
                joints.append(key.replace('_percentiles', '').replace('_', ' ').title())
                p50_values.append(values['p50'])
                p90_values.append(values['p90'])

        fig.add_trace(go.Bar(
            name='50th Percentile',
            x=joints,
            y=p50_values,
            marker_color='lightblue',
            text=[f'{v:.1f}°' for v in p50_values],
            textposition='auto'
        ))

        fig.add_trace(go.Bar(
            name='90th Percentile',
            x=joints,
            y=p90_values,
            marker_color='lightcoral',
            text=[f'{v:.1f}°' for v in p90_values],
            textposition='auto'
        ))

        # Update layout
        fig.update_layout(
            title='Joint Angle Percentiles - Interactive',
            xaxis_title='Joint',
            yaxis_title='Angle (degrees)',
            barmode='group',
            template='plotly_white',
            hovermode='x unified'
        )

        # Add threshold lines
        fig.add_hline(y=20, line_dash="dash", line_color="green",
                      annotation_text="20°", annotation_position="right")
        fig.add_hline(y=45, line_dash="dash", line_color="orange",
                      annotation_text="45°", annotation_position="right")
        fig.add_hline(y=60, line_dash="dash", line_color="red",
                      annotation_text="60°", annotation_position="right")

        # Save interactive plot
        output_file = output_dir / 'interactive_percentiles.html'
        fig.write_html(str(output_file))

    except ImportError:
        pass


def print_visualization_summary(output_dir: Path):
    """Print summary of generated visualizations"""
    logger = setup_logging()

    # Count generated files
    png_files = list(output_dir.glob('*.png'))
    pdf_files = list(output_dir.glob('*.pdf'))
    html_files = list(output_dir.glob('*.html'))
    video_files = list(output_dir.glob('*.mp4'))

    print("\n" + "=" * 60)
    print("VISUALIZATION GENERATION SUMMARY")
    print("=" * 60)
    print(f"Output Directory: {output_dir}")
    print(f"\nGenerated Files:")
    print(f"  PNG Figures: {len(png_files)}")
    print(f"  PDF Figures: {len(pdf_files)}")
    print(f"  HTML Reports: {len(html_files)}")
    print(f"  Annotated Videos: {len(video_files)}")

    if png_files:
        print(f"\nPNG Files:")
        for file in sorted(png_files)[:10]:  # Show first 10
            print(f"  • {file.name}")
        if len(png_files) > 10:
            print(f"  ... and {len(png_files) - 10} more")

    if html_files:
        print(f"\nInteractive Reports:")
        for file in html_files:
            print(f"  • {file.name}")

    if video_files:
        print(f"\nAnnotated Videos:")
        for file in video_files:
            print(f"  • {file.name}")

    print(f"\nTotal Files Generated: {len(png_files) + len(pdf_files) + len(html_files) + len(video_files)}")
    print("=" * 60)


if __name__ == "__main__":
    main()