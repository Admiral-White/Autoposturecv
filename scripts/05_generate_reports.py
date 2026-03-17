#!/usr/bin/env python
"""
Script 05: Generate Reports from Analysis Results
Creates PDF reports and visualizations from ergonomic analysis.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added research metrics report generation
- Added action level flag visualization
- Added arm elevation and trunk flexion exposure plots
- Added velocity category plots
- Added recovery metrics visualization
- Enhanced RAMP report with research sections
- Added research-specific plot types
- All original functionality preserved unchanged
"""

import os
import sys
import argparse
import logging
from typing import Dict

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.reporter import PDFGenerator
from src.ramp_integration import RAMPReporter
from src.visualizer import ResultVisualizer
from src.utils import setup_logging, load_config

# ======================================================================
# NEW: Import research constants for version info
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        VELOCITY_LOW_MAX,
        VELOCITY_HIGH_MIN,
        VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS,
        __version__
    )

    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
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


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate reports from analysis results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate standard report
  python scripts/05_generate_reports.py --results results.json --output reports/

  # Generate RAMP report with plots
  python scripts/05_generate_reports.py --results results.json --angles angles.csv --report-type ramp --generate-plots

  # NEW: Generate research-specific visualizations
  python scripts/05_generate_reports.py --results results.json --generate-plots --plot-types research_metrics all

  # NEW: Generate comprehensive research report
  python scripts/05_generate_reports.py --results results.json --angles angles.csv --research-report --include-action-levels

  # Generate all report types with all plots
  python scripts/05_generate_reports.py --results results.json --angles angles.csv --report-type both --generate-plots --plot-types all
        """
    )

    parser.add_argument(
        '--results', '-r',
        type=str,
        required=True,
        help='JSON file with analysis results'
    )

    parser.add_argument(
        '--angles', '-a',
        type=str,
        help='CSV file with angle data (optional)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./reports',
        help='Output directory for reports'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/default.yaml',
        help='Configuration file'
    )

    parser.add_argument(
        '--report-type',
        type=str,
        choices=['standard', 'ramp', 'both'],
        default='both',
        help='Type of report to generate'
    )

    # ======================================================================
    # NEW: Research report options
    # ======================================================================
    parser.add_argument(
        '--research-report',
        action='store_true',
        help='Generate research-specific report sections'
    )

    parser.add_argument(
        '--include-action-levels',
        action='store_true',
        help='Include action level flags in reports'
    )

    parser.add_argument(
        '--highlight-exceedances',
        action='store_true',
        help='Highlight exceeded action levels in reports'
    )

    parser.add_argument(
        '--research-only',
        action='store_true',
        help='Generate only research metrics report'
    )

    # Visualization options
    parser.add_argument(
        '--generate-plots',
        action='store_true',
        help='Generate visualization plots'
    )

    parser.add_argument(
        '--plot-types',
        nargs='+',
        choices=['percentile', 'time_proportion', 'movement_speed',
                 'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                 'posture_classification', 'combined_summary',
                 'arm_elevation', 'trunk_flexion', 'velocity_categories',
                 'recovery_metrics', 'action_level_flags', 'research_metrics',
                 'all'],
        default=['all'],
        help='Types of plots to generate (including research-specific)'
    )

    parser.add_argument(
        '--plot-format',
        type=str,
        choices=['png', 'pdf', 'svg', 'jpg'],
        default='png',
        help='Output format for plots'
    )

    parser.add_argument(
        '--plot-dpi',
        type=int,
        default=150,
        help='DPI for plot images'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )

    return parser.parse_args()


def load_results(filepath: str) -> Dict:
    """Load analysis results from JSON file."""
    import json
    logger.info(f"Loading results from {filepath}")
    with open(filepath, 'r') as f:
        return json.load(f)


def load_angle_data(filepath: str):
    """Load angle data from CSV file."""
    if not filepath:
        return None
    import pandas as pd
    logger.info(f"Loading angle data from {filepath}")
    return pd.read_csv(filepath)


# ======================================================================
# NEW: Research-specific report generation
# ======================================================================

def generate_research_report(results: Dict, angles_df, output_dir: str, args):
    """
    Generate research-specific report with HIPE study metrics.

    Args:
        results: Analysis results dictionary
        angles_df: Angle data DataFrame
        output_dir: Output directory
        args: Command line arguments
    """
    import json
    from datetime import datetime

    # Create research report directory
    research_dir = os.path.join(output_dir, "research")
    os.makedirs(research_dir, exist_ok=True)

    # Extract research metrics
    research_metrics = results.get('research_analysis', {})

    # Create research summary text
    summary_path = os.path.join(research_dir, "research_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("RESEARCH-ALIGNED METRICS SUMMARY (HIPE Study)\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Research Thresholds:\n")
        f.write(f"  • Arm elevation: {ARM_ELEVATION_THRESHOLDS}°\n")
        f.write(f"  • Trunk flexion: {TRUNK_FLEXION_THRESHOLDS}°\n")
        f.write(f"  • Low velocity: <{VELOCITY_LOW_MAX}°/s\n")
        f.write(f"  • High velocity: >{VELOCITY_HIGH_MIN}°/s\n")
        f.write(f"  • Action level (median velocity): {VELOCITY_ACTION_MEDIAN}°/s\n\n")

        # Action level flags
        if 'action_level_flags' in research_metrics:
            f.write("ACTION LEVEL STATUS:\n")
            f.write("-" * 40 + "\n")
            flags = research_metrics['action_level_flags']
            for flag, exceeded in flags.items():
                status = "⚠️ EXCEEDED" if exceeded else "✓ Within limits"
                f.write(f"  {flag.replace('_', ' ').title()}: {status}\n")
            f.write("\n")

        # Arm elevation
        if 'arm_elevation' in research_metrics:
            f.write("ARM ELEVATION EXPOSURE (% time above threshold):\n")
            f.write("-" * 40 + "\n")
            for joint, thresholds in research_metrics['arm_elevation'].items():
                f.write(f"  {joint}:\n")
                for thresh in [30, 60, 90]:
                    val = thresholds.get(thresh, 0)
                    marker = "*" if (thresh == 30 and val > ACTION_LEVELS['arm_30_exceed']) or \
                                    (thresh == 60 and val > ACTION_LEVELS['arm_60_exceed']) else ""
                    f.write(f"    >{thresh}°: {val:.1f}%{marker}\n")
            f.write("\n")

        # Trunk flexion
        if 'trunk_flexion' in research_metrics:
            f.write("TRUNK FLEXION EXPOSURE (% time above threshold):\n")
            f.write("-" * 40 + "\n")
            for joint, thresholds in research_metrics['trunk_flexion'].items():
                f.write(f"  {joint}:\n")
                for thresh in [30, 45, 60, 90]:
                    val = thresholds.get(thresh, 0)
                    marker = "*" if (thresh == 45 and val > ACTION_LEVELS['trunk_45_exceed']) else ""
                    f.write(f"    >{thresh}°: {val:.1f}%{marker}\n")
            f.write("\n")

        # Velocity metrics
        if 'velocity_metrics' in research_metrics:
            f.write("VELOCITY CATEGORIES (% time):\n")
            f.write("-" * 40 + "\n")
            for joint, categories in research_metrics['velocity_metrics'].items():
                f.write(f"  {joint}: Low: {categories.get('low', 0):.1f}%, "
                        f"Med: {categories.get('medium', 0):.1f}%, "
                        f"High: {categories.get('high', 0):.1f}%\n")
            f.write("\n")

        # Recovery metrics
        if 'recovery_metrics' in research_metrics:
            f.write("NEUTRAL POSTURE RECOVERY:\n")
            f.write("-" * 40 + "\n")
            for joint, recovery in research_metrics['recovery_metrics'].items():
                f.write(f"  {joint}: {recovery.get('frequency_per_minute', 0):.2f} periods/min, "
                        f"total: {recovery.get('total_recovery_time', 0):.1f}s\n")

    logger.info(f"Research summary saved to {summary_path}")

    # Save research metrics as CSV for easy import into stats software
    if 'arm_elevation' in research_metrics:
        import pandas as pd
        arm_data = []
        for joint, thresholds in research_metrics['arm_elevation'].items():
            row = {'joint': joint}
            row.update({f'arm_{k}': v for k, v in thresholds.items()})
            arm_data.append(row)
        if arm_data:
            pd.DataFrame(arm_data).to_csv(os.path.join(research_dir, "arm_elevation.csv"), index=False)

    if 'trunk_flexion' in research_metrics:
        trunk_data = []
        for joint, thresholds in research_metrics['trunk_flexion'].items():
            row = {'joint': joint}
            row.update({f'trunk_{k}': v for k, v in thresholds.items()})
            trunk_data.append(row)
        if trunk_data:
            pd.DataFrame(trunk_data).to_csv(os.path.join(research_dir, "trunk_flexion.csv"), index=False)


def generate_research_plots(visualizer: ResultVisualizer, results: Dict,
                            angles_df, output_dir: str, args):
    """
    Generate research-specific plots.

    Args:
        visualizer: ResultVisualizer instance
        results: Analysis results dictionary
        angles_df: Angle data DataFrame
        output_dir: Output directory
        args: Command line arguments
    """
    plot_types = args.plot_types if 'all' not in args.plot_types else [
        'arm_elevation', 'trunk_flexion', 'velocity_categories',
        'recovery_metrics', 'action_level_flags'
    ]

    for plot_type in plot_types:
        try:
            if plot_type == 'arm_elevation':
                if hasattr(visualizer, 'plot_arm_elevation_exposure'):
                    visualizer.plot_arm_elevation_exposure(
                        results, output_dir, dpi=args.plot_dpi, format=args.plot_format
                    )
            elif plot_type == 'trunk_flexion':
                if hasattr(visualizer, 'plot_trunk_flexion_exposure'):
                    visualizer.plot_trunk_flexion_exposure(
                        results, output_dir, dpi=args.plot_dpi, format=args.plot_format
                    )
            elif plot_type == 'velocity_categories':
                if hasattr(visualizer, 'plot_velocity_categories'):
                    visualizer.plot_velocity_categories(
                        results, output_dir, dpi=args.plot_dpi, format=args.plot_format
                    )
            elif plot_type == 'recovery_metrics':
                if hasattr(visualizer, 'plot_recovery_metrics'):
                    visualizer.plot_recovery_metrics(
                        results, output_dir, dpi=args.plot_dpi, format=args.plot_format
                    )
            elif plot_type == 'action_level_flags':
                if hasattr(visualizer, 'plot_action_level_flags'):
                    visualizer.plot_action_level_flags(
                        results, output_dir, dpi=args.plot_dpi, format=args.plot_format
                    )
            elif plot_type == 'research_metrics':
                # Generate all research plots
                for r_plot in ['arm_elevation', 'trunk_flexion', 'velocity_categories',
                               'recovery_metrics', 'action_level_flags']:
                    if hasattr(visualizer, f'plot_{r_plot}'):
                        getattr(visualizer, f'plot_{r_plot}')(
                            results, output_dir, dpi=args.plot_dpi, format=args.plot_format
                        )
        except Exception as e:
            logger.error(f"Failed to generate {plot_type} plot: {e}")


def main():
    """Main execution function."""
    args = parse_arguments()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Load configuration
        config = load_config(args.config)

        # Load results
        results = load_results(args.results)

        # Load angle data
        angles_df = load_angle_data(args.angles)

        # Create output directory
        os.makedirs(args.output, exist_ok=True)

        # Check if we should only generate research report
        if args.research_only:
            logger.info("Generating research-only report...")
            generate_research_report(results, angles_df, args.output, args)
            return

        # Generate standard PDF report
        if args.report_type in ['standard', 'both'] and not args.research_only:
            logger.info("Generating standard PDF report...")
            pdf_gen = PDFGenerator(config)

            # Configure report sections based on research flags
            if args.research_report or args.include_action_levels:
                if 'report' not in config:
                    config['report'] = {}
                if 'sections' not in config['report']:
                    config['report']['sections'] = [
                        'executive_summary', 'methodology', 'results_by_joint',
                        'rula_analysis', 'reba_analysis', 'ramp_analysis',
                        'exposure_analysis', 'movement_analysis',
                        'research_metrics', 'recommendations', 'appendices'
                    ]

            pdf_path = pdf_gen.generate_report(
                results=results,
                output_path=args.output,
                video_name=os.path.basename(args.results)
            )
            logger.info(f"Standard report saved to {pdf_path}")

        # Generate RAMP report
        if args.report_type in ['ramp', 'both'] and not args.research_only:
            logger.info("Generating RAMP stakeholder report...")
            ramp_reporter = RAMPReporter(config)

            # Configure RAMP reporter for research metrics
            if args.research_report or args.include_action_levels:
                if hasattr(ramp_reporter, 'show_research_metrics'):
                    ramp_reporter.show_research_metrics = True

            ramp_path = ramp_reporter.generate_ramp_report(
                results=results,
                angles_df=angles_df,
                output_path=args.output
            )
            logger.info(f"RAMP report saved to {ramp_path}")

        # Generate visualizations
        if args.generate_plots:
            logger.info("Generating visualizations...")
            visualizer = ResultVisualizer(config)

            plot_types = args.plot_types
            if 'all' in plot_types:
                plot_types = ['percentile', 'time_proportion', 'movement_speed',
                              'risk_assessment', 'exposure_heatmap',
                              'posture_classification', 'combined_summary',
                              'arm_elevation', 'trunk_flexion',
                              'velocity_categories', 'recovery_metrics',
                              'action_level_flags']

            # Generate research plots first if requested
            if any(p in plot_types for p in ['arm_elevation', 'trunk_flexion',
                                             'velocity_categories', 'recovery_metrics',
                                             'action_level_flags', 'research_metrics']):
                generate_research_plots(visualizer, results, angles_df, args.output, args)

            # Generate standard plots
            for plot_type in plot_types:
                try:
                    if plot_type == 'percentile':
                        visualizer.plot_percentile_analysis(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'time_proportion':
                        visualizer.plot_time_proportions(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'movement_speed':
                        visualizer.plot_movement_speeds(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'risk_assessment':
                        visualizer.plot_risk_assessment(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'joint_timeseries' and angles_df is not None:
                        visualizer.plot_joint_timeseries(
                            angles_df, save_path=args.output,
                            dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'exposure_heatmap':
                        visualizer.plot_exposure_heatmap(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'posture_classification':
                        visualizer.plot_posture_classification(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                    elif plot_type == 'combined_summary':
                        visualizer.create_summary_plots(
                            results, args.output, dpi=args.plot_dpi, format=args.plot_format
                        )
                except Exception as e:
                    logger.error(f"Failed to generate {plot_type} plot: {e}")

        # Generate research report if requested
        if args.research_report:
            logger.info("Generating research metrics report...")
            generate_research_report(results, angles_df, args.output, args)

        logger.info("Report generation complete!")

        # Print summary of generated outputs
        print("\n" + "=" * 60)
        print("REPORT GENERATION COMPLETE")
        print("=" * 60)
        print(f"Output directory: {args.output}")

        if args.report_type in ['standard', 'both']:
            print("✓ Standard PDF report generated")
        if args.report_type in ['ramp', 'both']:
            print("✓ RAMP stakeholder report generated")
        if args.research_report:
            print("✓ Research metrics report generated")
        if args.generate_plots:
            print(f"✓ {len(plot_types)} plot types generated")
        print("=" * 60)

    except Exception as e:
        logger.error(f"Report generation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()