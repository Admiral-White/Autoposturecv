#!/usr/bin/env python3
"""
AutoPostureCV Command Line Interface
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging, load_config, validate_video_file
from src.pose_estimator import PoseEstimator, MultiViewPoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer
from src.visualizer import ResultVisualizer
from src.reporter import ReportGenerator
from src.ramp_integration import RAMPExtractor, RAMPReportGenerator
import pandas as pd
import json

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(
        description='AutoPostureCV: Computer Vision System for Automotive Repair Posture Assessment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  autoposturecv analyze --video repair_video.mp4 --output results/
  autoposturecv batch --input videos/ --config config/custom.yaml
  autoposturecv visualize --data results/analysis.json --output figures/
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze single video')
    analyze_parser.add_argument('--video', type=str, required=True,
                                help='Input video file')
    analyze_parser.add_argument('--output', type=str, required=True,
                                help='Output directory')
    analyze_parser.add_argument('--config', type=str, default='config/default.yaml',
                                help='Configuration file')
    analyze_parser.add_argument('--task', type=str, default='general',
                                help='Task type (oil_change, brake_repair, etc.)')
    analyze_parser.add_argument('--visualize', action='store_true',
                                help='Generate visualizations')
    analyze_parser.add_argument('--ramp-report', action='store_true',
                                help='Generate RAMP-compliant report')

    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch process multiple videos')
    batch_parser.add_argument('--input', type=str, required=True,
                              help='Input directory with videos')
    batch_parser.add_argument('--output', type=str, required=True,
                              help='Output directory')
    batch_parser.add_argument('--config', type=str, default='config/default.yaml',
                              help='Configuration file')

    # Visualize command
    viz_parser = subparsers.add_parser('visualize', help='Generate visualizations')
    viz_parser.add_argument('--data', type=str, required=True,
                            help='Analysis results JSON file')
    viz_parser.add_argument('--output', type=str, required=True,
                            help='Output directory for figures')
    viz_parser.add_argument('--video', type=str,
                            help='Original video for annotation (optional)')

    # Report command
    report_parser = subparsers.add_parser('report', help='Generate comprehensive report')
    report_parser.add_argument('--data', type=str, required=True,
                               help='Analysis results JSON file')
    report_parser.add_argument('--output', type=str, required=True,
                               help='Output directory for PDF reports')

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
        'config_file': args.config
    }

    # Save results with video name
    results_json = Path(args.output) / f'{video_name}_analysis_results.json'
    with open(results_json, 'w') as f:
        json.dump(ergo_results, f, indent=2, default=str)

    logger.info(f"Analysis results saved to {results_json}")

    # Generate PDF analysis report
    logger.info("Generating PDF analysis report...")
    try:
        report_generator = ReportGenerator(config)
        report_pdf = Path(args.output) / f'{video_name}_report.pdf'
        report_generator.generate_pdf_report(ergo_results, str(report_pdf))
        logger.info(f"PDF report saved to {report_pdf}")
    except Exception as e:
        logger.error(f"PDF report generation failed: {e}")

    # Generate RAMP report
    logger.info("Generating RAMP-compliant report...")
    try:
        ramp1_path = 'config/RAMP I (RAMP 2.0 Preliminary version 2024).pdf'
        ramp2_path = 'config/RAMP II (RAMP 2.0 Preliminary version 2, 2024).pdf'
        
        extractor = RAMPExtractor(ramp1_path, ramp2_path)
        guidelines = extractor.extract_ramp_guidelines()
        
        ramp_generator = RAMPReportGenerator(guidelines)
        ramp_report_path = Path(args.output) / f'{video_name}_RAMP_report.pdf'
        ramp_generator.generate_ramp_report(ergo_results, str(ramp_report_path))
        
        logger.info(f"RAMP report saved to {ramp_report_path}")
    except Exception as e:
        logger.error(f"RAMP report generation failed: {e}")

    # Generate visualizations if requested
    if args.visualize:
        logger.info("Generating visualizations...")
        try:
            # Create subfolder for plots
            plots_dir = Path(args.output) / f'{video_name}_plots'
            plots_dir.mkdir(exist_ok=True)
            
            visualizer.create_summary_plots(ergo_results, str(plots_dir))
            
            # Create annotated video with video name
            if Path(args.video).exists():
                annotated_video = Path(args.output) / f'{video_name}_annotated.mp4'
                visualizer.create_annotated_video(
                    args.video, angles_df, str(annotated_video)
                )
                logger.info(f"Annotated video saved to {annotated_video}")
        except Exception as e:
            logger.error(f"Visualization failed: {e}")

    logger.info("Analysis completed successfully!")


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
            visualize=True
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

    # Generate plots
    visualizer.create_summary_plots(analysis_results, str(output_dir))
    logger.info(f"Visualizations saved to {output_dir}")

    # Create annotated video if original video provided
    if args.video and Path(args.video).exists():
        # Try to find angles data
        data_dir = Path(args.data).parent
        video_name = analysis_results.get('metadata', {}).get('video_name', 'video')
        
        # Try multiple possible angles file names
        angles_csv = None
        for possible_name in [f'{video_name}_angles.csv', 'angles.csv']:
            test_path = data_dir / possible_name
            if test_path.exists():
                angles_csv = test_path
                break

        if angles_csv and angles_csv.exists():
            angles_df = pd.read_csv(angles_csv)
            annotated_video = output_dir / f'{video_name}_annotated.mp4'
            visualizer.create_annotated_video(
                args.video, angles_df, str(annotated_video)
            )
            logger.info(f"Annotated video saved to {annotated_video}")
        else:
            logger.warning(f"Angles CSV not found in {data_dir}. Skipping annotated video.")
    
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
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate PDF filename with video name
    pdf_filename = f"{video_name}_report.pdf"
    output_path = output_dir / pdf_filename
    
    # Check if output file is already open
    if output_path.exists():
        try:
            with open(output_path, 'ab') as f:
                pass
        except PermissionError:
            logger.error(f"Cannot write to {output_path} - file is open in another program.")
            logger.error("Please close the PDF file and try again.")
            sys.exit(1)

    # Load configuration
    config_path = analysis_results.get('metadata', {}).get('config_file', 'config/default.yaml')
    if Path(config_path).exists():
        config = load_config(config_path)
    else:
        config = load_config('config/default.yaml')

    # Initialize report generator
    report_generator = ReportGenerator(config)

    # Generate report
    try:
        report_generator.generate_pdf_report(analysis_results, str(output_path))
        logger.info(f"PDF report saved to {output_path}")
    except PermissionError:
        logger.error(f"Cannot write to {output_path} - file is open in another program.")
        logger.error("Please close the PDF file and try again.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to generate PDF report: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()