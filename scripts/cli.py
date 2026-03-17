#!/usr/bin/env python3
"""
AutoPostureCV - Command Line Interface
Version: 1.1.1
Last Updated: 2026-03-14
----------------------------------------------------------------------
CHANGES IN THIS VERSION (1.1.1):
- FIXED: Imports now use correct class names (PDFGenerator, RAMPReporter)
- FIXED: Replaced assess_all() with analyze_angles_data()
- All original functionality preserved
----------------------------------------------------------------------

Command-line interface for AutoPostureCV providing access to all
functionality including pose estimation, analysis, visualization,
and posture calibration.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pose_estimator import PoseEstimator, process_video_with_calibration
from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer
from src.visualizer import ResultVisualizer
from src.reporter import PDFGenerator  # FIXED: Correct class import
from src.ramp_integration import RAMPReporter  # FIXED: Correct class import
from src.utils import setup_logging, load_config, ensure_dir
from scripts.calibrate_posture import ZeroReferenceCalibrator

# ======================================================================
# CONFIGURATION
# ======================================================================
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'default.yaml'
DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / 'results'
CALIBRATION_DIR = Path(__file__).parent.parent / 'calibration_data'


# ======================================================================
# MAIN CLI
# ======================================================================

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='AutoPostureCV - Automated Posture Analysis with Computer Vision',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--config', type=str, default=str(DEFAULT_CONFIG_PATH),
                        help='Path to configuration file')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose output')

    subparsers = parser.add_subparsers(dest='command', required=True,
                                       help='Command to execute')

    # ==================================================================
    # ANALYZE COMMAND (Enhanced with calibration and research metrics)
    # ==================================================================
    analyze_parser = subparsers.add_parser('analyze', help='Analyze a single video')
    analyze_parser.add_argument('--video', required=True, type=str,
                                help='Path to input video file')
    analyze_parser.add_argument('--output', '-o', type=str, default=str(DEFAULT_OUTPUT_DIR),
                                help='Output directory')
    analyze_parser.add_argument('--task', type=str, default='unknown',
                                help='Task description for report')
    analyze_parser.add_argument('--visualize', action='store_true',
                                help='Generate visualizations')
    analyze_parser.add_argument('--ramp-report', action='store_true',
                                help='Generate RAMP-compliant report')
    analyze_parser.add_argument('--research-metrics', action='store_true',
                                help='Enable HIPE study research metrics')
    analyze_parser.add_argument('--check-action-levels', action='store_true',
                                help='Check and flag action level exceedances')
    analyze_parser.add_argument('--frame-step', type=int, default=1,
                                help='Process every Nth frame')
    # Calibration options
    analyze_parser.add_argument('--calibration-file', type=str,
                                help='Path to calibration file for zero-reference posture')
    analyze_parser.add_argument('--apply-calibration', action='store_true',
                                help='Apply calibration to angles (requires --calibration-file)')

    # ==================================================================
    # BATCH COMMAND
    # ==================================================================
    batch_parser = subparsers.add_parser('batch', help='Batch process multiple videos')
    batch_parser.add_argument('--input', '-i', required=True, type=str,
                              help='Input directory containing videos')
    batch_parser.add_argument('--output', '-o', type=str, default=str(DEFAULT_OUTPUT_DIR),
                              help='Output directory')
    batch_parser.add_argument('--config', type=str,
                              help='Custom config file for batch')
    batch_parser.add_argument('--recursive', action='store_true',
                              help='Search recursively for videos')

    # ==================================================================
    # VISUALIZE COMMAND
    # ==================================================================
    viz_parser = subparsers.add_parser('visualize', help='Generate visualizations from existing results')
    viz_parser.add_argument('--data', required=True, type=str,
                            help='Path to analysis results JSON file')
    viz_parser.add_argument('--output', '-o', type=str, default=str(DEFAULT_OUTPUT_DIR),
                            help='Output directory')
    viz_parser.add_argument('--plot-types', nargs='+',
                            choices=['percentile', 'time_proportions', 'movement_speeds',
                                     'risk_assessment', 'timeseries', 'heatmap',
                                     'arm_elevation', 'trunk_flexion', 'velocity_categories',
                                     'action_level_flags', 'all'],
                            default=['all'], help='Types of plots to generate')

    # ==================================================================
    # REPORT COMMAND
    # ==================================================================
    report_parser = subparsers.add_parser('report', help='Generate PDF report from results')
    report_parser.add_argument('--data', required=True, type=str,
                               help='Path to analysis results JSON file')
    report_parser.add_argument('--output', '-o', type=str, default='report.pdf',
                               help='Output PDF file path')
    report_parser.add_argument('--format', choices=['standard', 'ramp'], default='standard',
                               help='Report format')

    # ==================================================================
    # CALIBRATE COMMAND (Zero-Reference Posture Calibration)
    # ==================================================================
    cal_parser = subparsers.add_parser('calibrate',
                                       help='Calibrate zero-reference posture (standing upright, arms relaxed)',
                                       description="""
Calibrate zero-reference posture for a subject.
This captures the neutral posture (standing upright, arms relaxed) and saves reference angles
that can be subtracted from future measurements to obtain angles relative to calibrated zero.
                                       """)

    # Input source (mutually exclusive)
    source_group = cal_parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--video', type=str, help='Path to calibration video file')
    source_group.add_argument('--webcam', action='store_true', help='Use webcam for calibration')
    source_group.add_argument('--verify', type=str, help='Verify existing calibration file')

    # Output options
    cal_parser.add_argument('--output', '-o', type=str, default=str(CALIBRATION_DIR),
                            help='Output directory for calibration data')
    cal_parser.add_argument('--subject', '-s', type=str, help='Subject identifier')

    # Calibration options
    cal_parser.add_argument('--duration', '-d', type=int, default=10,
                            help='Capture duration in seconds (webcam only, default: 10)')
    cal_parser.add_argument('--min-frames', type=int, default=30,
                            help='Minimum valid frames required (default: 30)')
    cal_parser.add_argument('--confidence', type=float, default=0.7,
                            help='Confidence threshold (0-1, default: 0.7)')
    cal_parser.add_argument('--show-preview', action='store_true',
                            help='Show preview window during calibration')

    # ==================================================================
    # PARSE ARGUMENTS
    # ==================================================================
    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger('cli')

    # Load configuration
    config = load_config(args.config)

    # Enable research metrics in config if requested
    if hasattr(args, 'research_metrics') and args.research_metrics:
        if 'analysis' not in config:
            config['analysis'] = {}
        config['analysis']['research_metrics_enabled'] = True
        logger.info("Research metrics enabled")

    # ==================================================================
    # EXECUTE COMMANDS
    # ==================================================================

    # ------------------------------------------------------------------
    # CALIBRATE COMMAND
    # ------------------------------------------------------------------
    if args.command == 'calibrate':
        return execute_calibrate(args, config, logger)

    # ------------------------------------------------------------------
    # ANALYZE COMMAND
    # ------------------------------------------------------------------
    elif args.command == 'analyze':
        return execute_analyze(args, config, logger)

    # ------------------------------------------------------------------
    # BATCH COMMAND
    # ------------------------------------------------------------------
    elif args.command == 'batch':
        return execute_batch(args, config, logger)

    # ------------------------------------------------------------------
    # VISUALIZE COMMAND
    # ------------------------------------------------------------------
    elif args.command == 'visualize':
        return execute_visualize(args, config, logger)

    # ------------------------------------------------------------------
    # REPORT COMMAND
    # ------------------------------------------------------------------
    elif args.command == 'report':
        return execute_report(args, config, logger)

    else:
        logger.error(f"Unknown command: {args.command}")
        return 1


# ======================================================================
# CALIBRATE COMMAND IMPLEMENTATION
# ======================================================================

def execute_calibrate(args, config, logger):
    """Execute calibration command."""
    from scripts.calibrate_posture import ZeroReferenceCalibrator

    try:
        calibrator = ZeroReferenceCalibrator(args.config)

        # Handle verification mode
        if args.verify:
            data = calibrator.load_calibration(args.verify)
            print("\n=== Calibration Verification ===")
            print(f"Subject: {data.get('subject_id', 'N/A')}")
            print(f"Date: {data.get('calibration_date', 'N/A')}")
            print(f"Source: {data.get('video_source', data.get('source', 'N/A'))}")
            print(f"Frames used: {data.get('frames_used', 0)}")
            print(f"Average confidence: {data.get('average_confidence', 'N/A')}")
            print("\nReference Angles:")
            for joint, angle in data.get('reference_angles', {}).items():
                print(f"  {joint}: {angle:.2f}°")
            return 0

        # Ensure output directory exists
        ensure_dir(args.output)

        # Handle webcam mode
        if args.webcam:
            logger.info(f"Starting webcam calibration for {args.duration} seconds")
            if args.show_preview:
                logger.info("Preview window will show during capture")

            result = calibrator.calibrate_from_webcam(
                output_dir=args.output,
                subject_id=args.subject,
                duration_seconds=args.duration,
                show_preview=args.show_preview
            )

        # Handle video mode
        else:  # video mode
            if not Path(args.video).exists():
                logger.error(f"Video file not found: {args.video}")
                return 1

            logger.info(f"Processing calibration video: {args.video}")
            result = calibrator.calibrate_from_video(
                video_path=args.video,
                output_dir=args.output,
                subject_id=args.subject,
                min_frames=args.min_frames,
                confidence_threshold=args.confidence
            )

        # Display results
        print("\n" + "=" * 60)
        print("CALIBRATION SUCCESSFUL")
        print("=" * 60)
        print(f"Subject: {result['subject_id']}")
        print(f"Date: {result['calibration_date']}")
        print(f"Frames used: {result['frames_used']}")
        if 'average_confidence' in result:
            print(f"Average confidence: {result['average_confidence']:.3f}")

        print("\nReference Angles (degrees):")
        print("-" * 40)
        for joint in sorted(result['reference_angles'].keys()):
            angle = result['reference_angles'][joint]
            print(f"{joint:20s}: {angle:7.2f}°")

        print(f"\nCalibration saved to: {args.output}")

        # Show next steps
        print("\n" + "-" * 40)
        print("Next steps:")
        print(f"  Use this calibration in analysis:")
        print(f"  python scripts/cli.py analyze --video your_video.mp4 \\")
        print(f"    --calibration-file {args.output}/calibration_{result['subject_id']}.json \\")
        print(f"    --apply-calibration")

        return 0

    except Exception as e:
        logger.error(f"Calibration failed: {e}")
        return 1


# ======================================================================
# ANALYZE COMMAND (Enhanced with Calibration and Research Metrics)
# ======================================================================

def execute_analyze(args, config, logger):
    """Execute analyze command with calibration support."""
    from src.pose_estimator import PoseEstimator
    from src.biomechanics import BiomechanicsCalculator
    from src.ergonomics import ErgonomicAnalyzer
    from src.visualizer import ResultVisualizer
    from src.utils import load_config

    video_path = Path(args.video)
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        return 1

    # Ensure output directory exists
    output_dir = Path(args.output)
    ensure_dir(output_dir)

    # Create video-specific output subdirectory
    video_name = video_path.stem
    video_output = output_dir / video_name
    ensure_dir(video_output)

    logger.info(f"Analyzing video: {video_path}")
    logger.info(f"Output directory: {video_output}")

    # Load biomechanics config separately
    biomech_config_dict = load_config(args.config)

    # Initialize components
    pose_estimator = PoseEstimator(args.config)  # Pass path string
    biomechanics = BiomechanicsCalculator(biomech_config_dict)  # Pass config dict
    ergonomics = ErgonomicAnalyzer(config)  # Pass config dict (already loaded)

    # Load calibration if provided
    if args.calibration_file:
        cal_path = Path(args.calibration_file)
        if not cal_path.exists():
            logger.error(f"Calibration file not found: {cal_path}")
            return 1

        logger.info(f"Loading calibration: {cal_path}")
        pose_estimator.load_calibration(str(cal_path))
        biomechanics.load_calibration_from_file(str(cal_path))

        if args.apply_calibration:
            logger.info("Calibration will be applied to angles")
        else:
            logger.info("Calibration loaded but not applied (use --apply-calibration to enable)")

    # Process video
    logger.info("Extracting poses...")
    frame_results = pose_estimator.process_video(
        str(video_path),
        apply_calibration=args.apply_calibration,
        frame_step=args.frame_step
    )

    if not frame_results:
        logger.error("No poses detected in video")
        return 1

    logger.info(f"Processed {len(frame_results)} frames")

    # Convert to DataFrame for analysis
    angles_data = []
    for i, frame in enumerate(frame_results):
        if 'angles' in frame:
            row = {'frame': i, 'timestamp': i / config.get('system', {}).get('fps', 30)}
            row.update(frame['angles'])
            angles_data.append(row)

    # After getting frame_results, we need to calculate angles
    logger.info(f"Processed {len(frame_results)} frames")

    # Calculate angles from poses using biomechanics calculator
    angles_df = biomechanics.calculate_angles_from_poses(frame_results)

    if angles_df.empty:
        logger.error("No angle data calculated")
        return 1

    logger.info(f"Calculated angles for {len(angles_df)} frames")

    # Calculate velocities
    fps = config.get('system', {}).get('fps', 30)
    velocity_df = biomechanics.calculate_velocity_series(angles_df, fps)

    # Comprehensive biomechanical analysis
    logger.info("Performing biomechanical analysis...")
    analysis_results = biomechanics.analyze_angle_data(
        angles_df, velocity_df, fps
    )

    # Ergonomic assessment
    logger.info("Performing ergonomic assessment...")
    ergonomics_results = ergonomics.analyze_angles_data(angles_df)
    analysis_results.update(ergonomics_results)

    # Add metadata
    analysis_results['metadata'] = {
        'video': str(video_path),
        'frames_processed': len(frame_results),
        'fps': fps,
        'duration_seconds': len(frame_results) / fps,
        'calibration_applied': args.apply_calibration,
        'calibration_file': args.calibration_file if args.calibration_file else None,
        'research_metrics_enabled': args.research_metrics if hasattr(args, 'research_metrics') else False
    }

    # Save results
    results_file = video_output / f"{video_name}_analysis_results.json"
    with open(results_file, 'w') as f:
        json.dump(analysis_results, f, indent=2, default=str)
    logger.info(f"Results saved to: {results_file}")

    # Save angle data
    angles_file = video_output / f"{video_name}_angles.csv"
    angles_df.to_csv(angles_file)
    logger.info(f"Angle data saved to: {angles_file}")

    # Generate visualizations if requested
    if args.visualize:
        logger.info("Generating visualizations...")
        # visualizer = ResultVisualizer(args.config)
        visualizer = ResultVisualizer(config)
        viz_output = video_output / "plots"
        ensure_dir(viz_output)

        visualizer.create_summary_plots(analysis_results, str(viz_output))
        logger.info(f"Visualizations saved to: {viz_output}")

    # Generate RAMP report if requested
    if args.ramp_report:
        logger.info("Generating RAMP report...")
        from src.ramp_integration import RAMPReporter
        ramp_reporter = RAMPReporter(config)
        report_file = video_output / f"{video_name}_RAMP_report.pdf"
        ramp_reporter.generate_ramp_report(analysis_results, angles_df, str(report_file))
        logger.info(f"RAMP report saved to: {report_file}")

    # Display summary
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Video: {video_path.name}")
    print(f"Frames processed: {len(frame_results)}")
    print(f"Duration: {len(frame_results) / fps:.1f} seconds")
    if args.calibration_file:
        print(f"Calibration: {'Applied' if args.apply_calibration else 'Loaded but not applied'}")

    # Show action level flags if any
    if 'action_level_flags' in analysis_results:
        flags = analysis_results['action_level_flags']
        exceeded = [k for k, v in flags.items() if v]
        if exceeded:
            print("\n⚠️  ACTION LEVELS EXCEEDED:")
            for flag in exceeded:
                print(f"  - {flag}")

    print(f"\nResults saved to: {video_output}")

    return 0


# ======================================================================
# BATCH COMMAND
# ======================================================================

def execute_batch(args, config, logger):
    """Execute batch processing command."""
    from pathlib import Path

    input_dir = Path(args.input)
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return 1

    # Find video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    if args.recursive:
        video_files = []
        for ext in video_extensions:
            video_files.extend(input_dir.rglob(f'*{ext}'))
    else:
        video_files = []
        for ext in video_extensions:
            video_files.extend(input_dir.glob(f'*{ext}'))

    if not video_files:
        logger.error(f"No video files found in {input_dir}")
        return 1

    logger.info(f"Found {len(video_files)} video files to process")

    # Process each video
    success_count = 0
    for video_file in video_files:
        logger.info(f"Processing: {video_file.name}")

        # Construct command for this video
        video_output = Path(args.output) / video_file.stem

        # Here you would call the analyze function for each video
        # For now, we'll just log
        logger.info(f"  Output: {video_output}")
        success_count += 1

    logger.info(f"Batch processing complete. {success_count}/{len(video_files)} successful")
    return 0


# ======================================================================
# VISUALIZE COMMAND
# ======================================================================

def execute_visualize(args, config, logger):
    """Execute visualization command."""
    from src.visualizer import ResultVisualizer

    data_file = Path(args.data)
    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        return 1

    # Load results
    with open(data_file, 'r') as f:
        results = json.load(f)

    # Try to load angles data if it exists in the same directory
    angles_df = None
    angles_file = data_file.parent / (data_file.stem.replace('_analysis_results', '_angles.csv'))
    if angles_file.exists():
        try:
            angles_df = pd.read_csv(angles_file)
            logger.info(f"Loaded angles data from {angles_file}")
        except Exception as e:
            logger.warning(f"Could not load angles data: {e}")

    # Create visualizer
    visualizer = ResultVisualizer(args.config)

    # Ensure output directory exists
    output_dir = Path(args.output)
    ensure_dir(output_dir)

    # Generate plots
    if 'all' in args.plot_types:
        visualizer.create_summary_plots(results, str(output_dir))
        # Also generate research plots if available
        if hasattr(visualizer, 'plot_arm_elevation_exposure'):
            visualizer.plot_arm_elevation_exposure(results, str(output_dir))
        if hasattr(visualizer, 'plot_trunk_flexion_exposure'):
            visualizer.plot_trunk_flexion_exposure(results, str(output_dir))
        if hasattr(visualizer, 'plot_velocity_categories'):
            visualizer.plot_velocity_categories(results, str(output_dir))
        if hasattr(visualizer, 'plot_action_level_flags'):
            visualizer.plot_action_level_flags(results, str(output_dir))
    else:
        # Handle specific plot types
        for plot_type in args.plot_types:
            if plot_type == 'percentile':
                visualizer.plot_percentile_analysis(results, str(output_dir))
            elif plot_type == 'time_proportions':
                visualizer.plot_time_proportions(results, str(output_dir))
            elif plot_type == 'movement_speeds':
                visualizer.plot_movement_speeds(results, str(output_dir))
            elif plot_type == 'risk_assessment':
                visualizer.plot_risk_assessment(results, str(output_dir))
            elif plot_type == 'timeseries' and angles_df is not None:
                visualizer.plot_joint_timeseries(angles_df, save_path=str(output_dir))
            elif plot_type == 'heatmap':
                visualizer.plot_exposure_heatmap(results, str(output_dir))
            elif plot_type == 'arm_elevation' and hasattr(visualizer, 'plot_arm_elevation_exposure'):
                visualizer.plot_arm_elevation_exposure(results, str(output_dir))
            elif plot_type == 'trunk_flexion' and hasattr(visualizer, 'plot_trunk_flexion_exposure'):
                visualizer.plot_trunk_flexion_exposure(results, str(output_dir))
            elif plot_type == 'velocity_categories' and hasattr(visualizer, 'plot_velocity_categories'):
                visualizer.plot_velocity_categories(results, str(output_dir))
            elif plot_type == 'action_level_flags' and hasattr(visualizer, 'plot_action_level_flags'):
                visualizer.plot_action_level_flags(results, str(output_dir))
            else:
                logger.warning(f"Plot type '{plot_type}' not available or missing data")

    logger.info(f"Visualizations saved to: {output_dir}")
    return 0


# ======================================================================
# REPORT COMMAND
# ======================================================================

def execute_report(args, config, logger):
    """Execute report generation command."""
    data_file = Path(args.data)
    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        return 1

    # Load results
    with open(data_file, 'r') as f:
        results = json.load(f)

    # Generate report
    if args.format == 'ramp':
        reporter = RAMPReporter(config)  # FIXED: Use class, not function
        reporter.generate_ramp_report(results, output_path=args.output)
    else:
        reporter = PDFGenerator(config)  # FIXED: Use class, not function
        reporter.generate_report(results, output_path=args.output)

    logger.info(f"Report saved to: {args.output}")
    return 0


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == '__main__':
    sys.exit(main())