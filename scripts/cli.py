#!/usr/bin/env python3
"""
AutoPostureCV Command Line Interface
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path
import json
import pandas as pd

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging, load_config, validate_video_file
from src.pose_estimator import PoseEstimator, MultiViewPoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer
from src.visualizer import ResultVisualizer
from src.reporter import PDFGenerator  # Changed from ReportGenerator to PDFGenerator
from src.ramp_integration import RAMPReporter  # Changed from RAMPExtractor, RAMPReportGenerator
import pandas as pd
import json

logger = setup_logging()


def add_common_arguments(parser):
    """Add common arguments to parser."""
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory')
    return parser


def add_analysis_arguments(parser):
    """Add analysis-specific arguments to parser."""
    parser.add_argument('--video', type=str, required=True,
                        help='Input video file')
    parser.add_argument('--task', type=str, default='general',
                        help='Task type (oil_change, brake_repair, etc.)')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualizations')
    parser.add_argument('--ramp-report', action='store_true',
                        help='Generate RAMP-compliant stakeholder report')
    parser.add_argument('--save-detailed', action='store_true',
                        help='Save detailed per-frame scores')
    parser.add_argument('--generate-report', action='store_true',
                        help='Generate comprehensive PDF report')
    parser.add_argument('--rula-only', action='store_true',
                        help='Run only RULA analysis')
    parser.add_argument('--reba-only', action='store_true',
                        help='Run only REBA analysis')
    parser.add_argument('--ramp-only', action='store_true',
                        help='Run only RAMP analysis')
    parser.add_argument('--plot-types', nargs='+',
                        choices=['percentile', 'time_proportion', 'movement_speed',
                                 'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                                 'posture_classification', 'combined_summary', 'all'],
                        default=['all'],
                        help='Types of plots to generate')
    return parser


def main():
    parser = argparse.ArgumentParser(
        description='AutoPostureCV: Computer Vision System for Automotive Repair Posture Assessment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  autoposturecv analyze --video repair_video.mp4 --output results/ --visualize
  autoposturecv analyze --video repair_video.mp4 --output results/ --ramp-report --generate-report
  autoposturecv batch --input videos/ --output batch_results/ --config config/custom.yaml
  autoposturecv visualize --data results/analysis_results.json --output figures/
  autoposturecv report --data results/analysis_results.json --output reports/
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze single video')
    analyze_parser = add_common_arguments(analyze_parser)
    analyze_parser = add_analysis_arguments(analyze_parser)

    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch process multiple videos')
    batch_parser.add_argument('--input', type=str, required=True,
                              help='Input directory with videos')
    batch_parser = add_common_arguments(batch_parser)
    batch_parser.add_argument('--generate-reports', action='store_true',
                              help='Generate PDF reports for each video')
    batch_parser.add_argument('--save-detailed', action='store_true',
                              help='Save detailed scores')
    batch_parser.add_argument('--plot-types', nargs='+',
                              choices=['percentile', 'time_proportion', 'movement_speed',
                                       'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                                       'posture_classification', 'combined_summary', 'all'],
                              default=['all'],
                              help='Types of plots to generate')

    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Generate visualizations')
    viz_parser.add_argument('--data', type=str, required=True,
                            help='Analysis results JSON file')
    viz_parser.add_argument('--output', type=str, required=True,
                            help='Output directory for figures')
    viz_parser.add_argument('--video', type=str,
                            help='Original video for annotation (optional)')
    viz_parser.add_argument('--plot-types', nargs='+',
                            choices=['percentile', 'time_proportion', 'movement_speed',
                                     'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                                     'posture_classification', 'combined_summary', 'all'],
                            default=['all'],
                            help='Types of plots to generate')
    viz_parser.add_argument('--format', type=str, choices=['png', 'pdf', 'svg', 'jpg'],
                            default='png', help='Output image format')
    viz_parser.add_argument('--dpi', type=int, default=100,
                            help='DPI for output images')

    # Report command
    report_parser = subparsers.add_parser('report', help='Generate comprehensive report')
    report_parser.add_argument('--data', type=str, required=True,
                               help='Analysis results JSON file')
    report_parser.add_argument('--output', type=str, required=True,
                               help='Output directory for reports')
    report_parser.add_argument('--angles', type=str,
                               help='CSV file with angle data (optional)')
    report_parser.add_argument('--report-type', type=str,
                               choices=['standard', 'ramp', 'both'],
                               default='both',
                               help='Type of report to generate')
    report_parser.add_argument('--config', type=str, default='config/default.yaml',
                               help='Configuration file')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Create output directory
    Path(args.output).mkdir(parents=True, exist_ok=True)

    if args.command == 'analyze':
        analyze_video(args)
    elif args.command == 'batch':
        batch_process(args)
    elif args.command == 'visualize':
        generate_visualizations(args)
    elif args.command == 'report':
        generate_report(args)


def analyze_video(args):
    """Analyze single video file"""
    logger.info(f"Analyzing video: {args.video}")

    # Validate video file
    try:
        validate_video_file(args.video)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Video validation failed: {e}")
        return

    # Load configuration
    config = load_config(args.config)

    # Override config with command line arguments
    if 'analysis' not in config:
        config['analysis'] = {}

    if args.rula_only:
        config['analysis']['rula_enabled'] = True
        config['analysis']['reba_enabled'] = False
        config['analysis']['ramp_enabled'] = False
        logger.info("Running RULA-only analysis")
    elif args.reba_only:
        config['analysis']['rula_enabled'] = False
        config['analysis']['reba_enabled'] = True
        config['analysis']['ramp_enabled'] = False
        logger.info("Running REBA-only analysis")
    elif args.ramp_only:
        config['analysis']['rula_enabled'] = False
        config['analysis']['reba_enabled'] = False
        config['analysis']['ramp_enabled'] = True
        logger.info("Running RAMP-only analysis")

    # Get video filename without extension for output naming
    video_name = Path(args.video).stem

    # Initialize components
    pose_estimator = PoseEstimator(config)
    biomechanics = BiomechanicsCalculator(config)
    ergonomics = ErgonomicAnalyzer(config)
    visualizer = ResultVisualizer(config)

    # Process video
    logger.info("Extracting poses...")
    poses_data = []
    for batch in pose_estimator.process_video_batch(args.video, batch_size=32):
        poses_data.extend(batch)

    logger.info(f"Extracted {len(poses_data)} poses")

    # Calculate angles
    logger.info("Calculating joint angles...")
    angles_df = biomechanics.calculate_angles_from_poses(poses_data)

    if angles_df.empty:
        logger.error("No angles calculated. Exiting.")
        return

    # Save angles data with video name
    angles_csv = Path(args.output) / f'{video_name}_angles.csv'
    angles_df.to_csv(angles_csv, index=False)
    logger.info(f"Angles saved to {angles_csv}")

    # Perform ergonomic analysis
    logger.info("Performing ergonomic analysis...")
    ergo_results = ergonomics.analyze_angles_data(angles_df)

    # Add metadata
    ergo_results['metadata'] = {
        'video_file': args.video,
        'video_name': video_name,
        'task_type': args.task,
        'total_frames': len(angles_df),
        'analysis_timestamp': pd.Timestamp.now().isoformat(),
        'config_file': args.config,
        'rula_enabled': not args.reba_only and not args.ramp_only,
        'reba_enabled': not args.rula_only and not args.ramp_only,
        'ramp_enabled': not args.rula_only and not args.reba_only
    }

    # Save results with video name
    results_json = Path(args.output) / f'{video_name}_analysis_results.json'
    with open(results_json, 'w') as f:
        json.dump(ergo_results, f, indent=2, default=str)

    logger.info(f"Analysis results saved to {results_json}")

    # Save detailed scores if requested
    if args.save_detailed:
        save_detailed_scores(ergo_results, args.output, video_name)

    # Generate PDF report if requested
    if args.generate_report:
        generate_pdf_report(ergo_results, args.output, video_name, config)

    # Generate RAMP report if requested
    if args.ramp_report:
        generate_ramp_report(ergo_results, angles_df, args.output, video_name, config)

    # Generate visualizations if requested
    if args.visualize:
        generate_visualizations_from_results(ergo_results, angles_df, args, video_name, visualizer)

    logger.info("Analysis completed successfully!")


def save_detailed_scores(results: dict, output_dir: str, video_name: str):
    """Save detailed per-frame scores to CSV."""
    detailed_data = {}

    # Extract RULA scores
    if 'rula_analysis' in results and 'detailed_scores' in results['rula_analysis']:
        rula_detailed = results['rula_analysis']['detailed_scores']
        detailed_data['rula_score'] = [d.get('total', np.nan) for d in rula_detailed]
        detailed_data['rula_table_a'] = [d.get('table_a', np.nan) for d in rula_detailed]
        detailed_data['rula_table_b'] = [d.get('table_b', np.nan) for d in rula_detailed]

    # Extract REBA scores
    if 'reba_analysis' in results and 'detailed_scores' in results['reba_analysis']:
        reba_detailed = results['reba_analysis']['detailed_scores']
        detailed_data['reba_score'] = [d.get('total', np.nan) for d in reba_detailed]
        detailed_data['reba_group_a'] = [d.get('group_a', np.nan) for d in reba_detailed]
        detailed_data['reba_group_b'] = [d.get('group_b', np.nan) for d in reba_detailed]

    # Extract RAMP scores
    if 'ramp_analysis' in results and 'detailed_scores' in results['ramp_analysis']:
        ramp_detailed = results['ramp_analysis']['detailed_scores']
        detailed_data['ramp_score'] = [d.get('ramp_score', np.nan) for d in ramp_detailed]

    if detailed_data:
        # Find the maximum length
        max_len = max(len(arr) for arr in detailed_data.values())

        # Pad all arrays to the same length
        for key, arr in detailed_data.items():
            if len(arr) < max_len:
                detailed_data[key] = arr + [np.nan] * (max_len - len(arr))

        detailed_df = pd.DataFrame(detailed_data)
        detailed_path = Path(output_dir) / f'{video_name}_detailed_scores.csv'
        detailed_df.to_csv(detailed_path, index=False)
        logger.info(f"Detailed scores saved to {detailed_path}")


def generate_pdf_report(results: dict, output_dir: str, video_name: str, config: dict):
    """Generate standard PDF report."""
    try:
        pdf_gen = PDFGenerator(config)
        pdf_path = pdf_gen.generate_report(
            results=results,
            output_path=output_dir,
            video_name=video_name
        )
        logger.info(f"PDF report saved to {pdf_path}")
    except Exception as e:
        logger.error(f"PDF report generation failed: {e}")


def generate_ramp_report(results: dict, angles_df: pd.DataFrame,
                         output_dir: str, video_name: str, config: dict):
    """Generate RAMP stakeholder report."""
    try:
        ramp_reporter = RAMPReporter(config)
        ramp_path = ramp_reporter.generate_ramp_report(
            results=results,
            angles_df=angles_df,
            output_path=output_dir,
            filename=f"{video_name}_RAMP_report.pdf"
        )
        logger.info(f"RAMP report saved to {ramp_path}")

        # Also export JSON for integration
        ramp_reporter.export_ramp_json(results, output_dir)

    except Exception as e:
        logger.error(f"RAMP report generation failed: {e}")


def generate_visualizations_from_results(results: dict, angles_df: pd.DataFrame,
                                         args, video_name: str, visualizer: ResultVisualizer):
    """Generate visualizations from analysis results."""
    try:
        # Create subfolder for plots
        plots_dir = Path(args.output) / f'{video_name}_plots'
        plots_dir.mkdir(exist_ok=True)

        plot_types = args.plot_types
        if 'all' in plot_types:
            plot_types = ['percentile', 'time_proportion', 'movement_speed',
                          'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                          'posture_classification', 'combined_summary']

        for plot_type in plot_types:
            try:
                if plot_type == 'percentile':
                    visualizer.plot_percentile_analysis(results, str(plots_dir))
                elif plot_type == 'time_proportion':
                    visualizer.plot_time_proportions(results, str(plots_dir))
                elif plot_type == 'movement_speed':
                    visualizer.plot_movement_speeds(results, str(plots_dir))
                elif plot_type == 'risk_assessment':
                    visualizer.plot_risk_assessment(results, str(plots_dir))
                elif plot_type == 'joint_timeseries':
                    visualizer.plot_joint_timeseries(angles_df, save_path=str(plots_dir))
                elif plot_type == 'exposure_heatmap':
                    visualizer.plot_exposure_heatmap(results, str(plots_dir))
                elif plot_type == 'posture_classification':
                    visualizer.plot_posture_classification(results, str(plots_dir))
                elif plot_type == 'combined_summary':
                    visualizer.create_summary_plots(results, str(plots_dir))
            except Exception as e:
                logger.error(f"Failed to generate {plot_type} plot: {e}")

        logger.info(f"Visualizations saved to {plots_dir}")

        # Create annotated video
        if Path(args.video).exists():
            annotated_video = Path(args.output) / f'{video_name}_annotated.mp4'
            visualizer.create_annotated_video(
                args.video, angles_df, str(annotated_video)
            )
            logger.info(f"Annotated video saved to {annotated_video}")

    except Exception as e:
        logger.error(f"Visualization failed: {e}")


def batch_process(args):
    """Batch process multiple videos"""
    input_path = Path(args.input)
    output_path = Path(args.output)

    # Find video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(input_path.glob(f'*{ext}'))
        video_files.extend(input_path.glob(f'*{ext.upper()}'))

    if not video_files:
        logger.error(f"No video files found in {args.input}")
        return

    logger.info(f"Found {len(video_files)} video files")

    # Process each video
    for video_file in video_files:
        video_output = output_path / video_file.stem
        video_output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Processing {video_file.name}...")

        # Create argument namespace for this video
        video_args = argparse.Namespace(
            video=str(video_file),
            output=str(video_output),
            config=args.config,
            task='general',
            visualize=True,
            ramp_report=args.generate_reports,
            save_detailed=args.save_detailed,
            generate_report=args.generate_reports,
            plot_types=args.plot_types,
            rula_only=False,
            reba_only=False,
            ramp_only=False
        )

        try:
            analyze_video(video_args)
            logger.info(f"Completed {video_file.name}")
        except Exception as e:
            logger.error(f"Failed to process {video_file.name}: {str(e)}")

    # Generate batch summary
    generate_batch_summary(output_path)


def generate_batch_summary(output_path):
    """Generate summary of batch processing"""
    summary = {
        'processed_videos': [],
        'summary_statistics': {}
    }

    for result_dir in output_path.iterdir():
        if result_dir.is_dir():
            result_file = result_dir / 'analysis_results.json'
            if result_file.exists():
                with open(result_file, 'r') as f:
                    results = json.load(f)
                    summary['processed_videos'].append({
                        'name': result_dir.name,
                        'results': results.get('metadata', {})
                    })

    summary_file = output_path / 'batch_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Batch summary saved to {summary_file}")


def generate_visualizations(args):
    """Generate visualizations from analysis results"""
    logger.info(f"Generating visualizations from {args.data}")

    # Check if output looks like a PDF file
    if args.output.lower().endswith('.pdf'):
        logger.error("Error: --output should be a directory for visualizations, not a PDF file.")
        logger.error("Use 'report' command to generate PDF reports:")
        logger.error(f"  python scripts/cli.py report --data \"{args.data}\" --output {args.output}")
        sys.exit(1)

    # Check if data file exists
    if not Path(args.data).exists():
        logger.error(f"Data file not found: {args.data}")
        sys.exit(1)

    # Load results
    try:
        with open(args.data, 'r') as f:
            analysis_results = json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON file: {e}")
        sys.exit(1)

    # Load configuration
    config_path = analysis_results.get('metadata', {}).get('config_file', 'config/default.yaml')
    if Path(config_path).exists():
        config = load_config(config_path)
    else:
        config = load_config('config/default.yaml')

    # Initialize visualizer
    visualizer = ResultVisualizer(config)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load angle data if available
    angles_df = None
    if args.video:
        # Try to find angles data
        data_dir = Path(args.data).parent
        video_name = analysis_results.get('metadata', {}).get('video_name', 'video')
        angles_csv = data_dir / f'{video_name}_angles.csv'
        if angles_csv.exists():
            angles_df = pd.read_csv(angles_csv)
            logger.info(f"Loaded angle data from {angles_csv}")

    # Generate plots based on plot types
    plot_types = args.plot_types
    if 'all' in plot_types:
        plot_types = ['percentile', 'time_proportion', 'movement_speed',
                      'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                      'posture_classification', 'combined_summary']

    for plot_type in plot_types:
        try:
            if plot_type == 'percentile':
                visualizer.plot_percentile_analysis(analysis_results, str(output_dir),
                                                    format=args.format, dpi=args.dpi)
            elif plot_type == 'time_proportion':
                visualizer.plot_time_proportions(analysis_results, str(output_dir),
                                                 format=args.format, dpi=args.dpi)
            elif plot_type == 'movement_speed':
                visualizer.plot_movement_speeds(analysis_results, str(output_dir),
                                                format=args.format, dpi=args.dpi)
            elif plot_type == 'risk_assessment':
                visualizer.plot_risk_assessment(analysis_results, str(output_dir),
                                                format=args.format, dpi=args.dpi)
            elif plot_type == 'joint_timeseries' and angles_df is not None:
                visualizer.plot_joint_timeseries(angles_df, save_path=str(output_dir),
                                                 format=args.format, dpi=args.dpi)
            elif plot_type == 'exposure_heatmap':
                visualizer.plot_exposure_heatmap(analysis_results, str(output_dir),
                                                 format=args.format, dpi=args.dpi)
            elif plot_type == 'posture_classification':
                visualizer.plot_posture_classification(analysis_results, str(output_dir),
                                                       format=args.format, dpi=args.dpi)
            elif plot_type == 'combined_summary':
                visualizer.create_summary_plots(analysis_results, str(output_dir),
                                                format=args.format, dpi=args.dpi)
        except Exception as e:
            logger.error(f"Failed to generate {plot_type} plot: {e}")

    logger.info(f"Visualizations saved to {output_dir}")

    # Create annotated video if original video provided
    if args.video and Path(args.video).exists() and angles_df is not None:
        annotated_video = output_dir / f'{Path(args.video).stem}_annotated.mp4'
        visualizer.create_annotated_video(
            args.video, angles_df, str(annotated_video)
        )
        logger.info(f"Annotated video saved to {annotated_video}")

    logger.info("Visualization generation completed!")


def generate_report(args):
    """Generate comprehensive PDF report"""
    logger.info(f"Generating report from {args.data}")

    # Check if data file exists
    if not Path(args.data).exists():
        logger.error(f"Data file not found: {args.data}")
        sys.exit(1)

    # Load results
    try:
        with open(args.data, 'r') as f:
            analysis_results = json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON file: {e}")
        sys.exit(1)

    # Get video name from metadata or filename
    video_name = analysis_results.get('metadata', {}).get('video_name')
    if not video_name:
        # Extract from JSON filename if metadata missing
        data_filename = Path(args.data).stem
        video_name = data_filename.replace('_analysis_results', '')

    # Load angle data if provided
    angles_df = None
    if args.angles and Path(args.angles).exists():
        angles_df = pd.read_csv(args.angles)
        logger.info(f"Loaded angle data from {args.angles}")

    # Load configuration
    config = load_config(args.config)

    # Generate reports based on type
    if args.report_type in ['standard', 'both']:
        try:
            pdf_gen = PDFGenerator(config)
            pdf_path = pdf_gen.generate_report(
                results=analysis_results,
                output_path=args.output,
                video_name=video_name
            )
            logger.info(f"Standard PDF report saved to {pdf_path}")
        except Exception as e:
            logger.error(f"Standard report generation failed: {e}")

    if args.report_type in ['ramp', 'both']:
        try:
            ramp_reporter = RAMPReporter(config)
            ramp_path = ramp_reporter.generate_ramp_report(
                results=analysis_results,
                angles_df=angles_df,
                output_path=args.output,
                filename=f"{video_name}_RAMP_report.pdf"
            )
            logger.info(f"RAMP report saved to {ramp_path}")
        except Exception as e:
            logger.error(f"RAMP report generation failed: {e}")

    logger.info("Report generation completed!")


if __name__ == "__main__":
    main()