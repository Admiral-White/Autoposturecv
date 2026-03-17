#!/usr/bin/env python
"""
Script 04: Analyze Ergonomics from Angle Data
Calculates RULA, REBA, and RAMP scores from joint angles.

Version: 1.2.0
Last Updated: 2026-03-14
----------------------------------------------------------------------
CHANGES IN THIS VERSION (1.2.0):
- ADDED: HIPE study compliance - passes through filtering metadata
- ADDED: Duration information in research metrics
- FIXED: Research metrics now use actual analysis window
- All previous fixes preserved
----------------------------------------------------------------------
"""

import os
import sys
import argparse
import json
import logging
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ergonomics import ErgonomicAnalyzer
from src.utils import setup_logging, load_config, load_calibration
from src.reporter import PDFGenerator

# ======================================================================
# NEW: Import research constants and classes
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        VELOCITY_LOW_MAX,
        VELOCITY_HIGH_MIN,
        VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )
    from src.ergonomics import ResearchExposureAnalyzer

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
        description='Analyze ergonomics from joint angle data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis
  python scripts/04_analyze_ergonomics.py --input angles.csv --output results/

  # Generate PDF report
  python scripts/04_analyze_ergonomics.py --input angles.csv --output results/ --generate-report

  # NEW: Include research metrics
  python scripts/04_analyze_ergonomics.py --input angles.csv --output results/ --research-metrics --check-action-levels

  # NEW: With calibration data
  python scripts/04_analyze_ergonomics.py --input angles.csv --output results/ --calibration-file calibration.json

  # NEW: Generate research-specific report
  python scripts/04_analyze_ergonomics.py --input angles.csv --output results/ --research-metrics --research-report

  # HIPE compliance (uses metadata from angle calculation)
  python scripts/04_analyze_ergonomics.py --input angles.csv --output results/ --research-metrics --hipe-compliance
        """
    )

    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Input CSV file with angle data'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./results',
        help='Output directory for results'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/default.yaml',
        help='Configuration file'
    )

    parser.add_argument(
        '--video-name',
        type=str,
        help='Original video name (for report)'
    )

    # ======================================================================
    # Calibration options
    # ======================================================================
    parser.add_argument(
        '--calibration-file',
        type=str,
        help='Path to calibration file for zero-reference posture'
    )

    # ======================================================================
    # Research metrics options
    # ======================================================================
    parser.add_argument(
        '--research-metrics',
        action='store_true',
        help='Calculate research-aligned exposure metrics'
    )

    parser.add_argument(
        '--check-action-levels',
        action='store_true',
        help='Check and flag action level exceedances'
    )

    parser.add_argument(
        '--velocity-categories',
        action='store_true',
        help='Calculate velocity category percentages'
    )

    parser.add_argument(
        '--recovery-metrics',
        action='store_true',
        help='Calculate neutral posture recovery metrics'
    )

    parser.add_argument(
        '--research-report',
        action='store_true',
        help='Generate research-specific report sections'
    )

    # ======================================================================
    # HIPE Study Compliance Options
    # ======================================================================
    parser.add_argument(
        '--hipe-compliance',
        action='store_true',
        help='Check HIPE compliance from metadata (requires angle_metadata.json)'
    )

    # Original options
    parser.add_argument(
        '--generate-report',
        action='store_true',
        help='Generate PDF report'
    )

    parser.add_argument(
        '--save-detailed',
        action='store_true',
        help='Save detailed scores per frame'
    )

    parser.add_argument(
        '--rula-only',
        action='store_true',
        help='Run only RULA analysis'
    )

    parser.add_argument(
        '--reba-only',
        action='store_true',
        help='Run only REBA analysis'
    )

    parser.add_argument(
        '--ramp-only',
        action='store_true',
        help='Run only RAMP analysis'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )

    return parser.parse_args()


def load_angle_data(filepath: str) -> pd.DataFrame:
    """
    Load angle data from CSV file.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame with angle data
    """
    logger.info(f"Loading angle data from {filepath}")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Input file not found: {filepath}")

    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} frames with columns: {list(df.columns)}")

    return df


def load_metadata(filepath: str) -> Optional[Dict]:
    """
    Load metadata JSON file if it exists.

    Args:
        filepath: Path to CSV file

    Returns:
        Metadata dictionary or None
    """
    metadata_path = Path(filepath).with_name(Path(filepath).stem.replace('_angles', '_angle_metadata.json'))

    if metadata_path.exists():
        try:
            with open(metadata_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load metadata from {metadata_path}: {e}")

    return None


def configure_analyzer(config_path: str, args, calibration_data: Dict = None) -> ErgonomicAnalyzer:
    """
    Configure the ergonomic analyzer based on arguments.

    Args:
        config_path: Path to configuration file
        args: Command line arguments
        calibration_data: Optional calibration reference angles

    Returns:
        Configured ErgonomicAnalyzer
    """
    # Load base configuration
    config = load_config(config_path)

    # Override with command line arguments
    if 'analysis' not in config:
        config['analysis'] = {}

    # Set research metrics enabled
    if args.research_metrics:
        config['analysis']['research_metrics_enabled'] = True
        logger.info("Research-aligned metrics enabled")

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

    if args.verbose:
        if 'logging' not in config:
            config['logging'] = {}
        config['logging']['level'] = 'DEBUG'

    return ErgonomicAnalyzer(config)


# ======================================================================
# Research metrics calculation
# ======================================================================

def calculate_research_metrics(angles_df: pd.DataFrame, args, config: Dict, metadata: Dict = None) -> Dict:
    """
    Calculate research-aligned exposure metrics.

    Args:
        angles_df: DataFrame with angle data
        args: Command line arguments
        config: Configuration dictionary
        metadata: Optional metadata from angle calculation

    Returns:
        Dictionary with research metrics
    """
    if not RESEARCH_AVAILABLE:
        logger.warning("Research metrics not available")
        return {}

    # Get FPS from config
    fps = config.get('system', {}).get('fps', 30)

    # Initialize analyzer
    research_analyzer = ResearchExposureAnalyzer(config)

    # Calculate metrics
    research_results = research_analyzer.analyze_joint_exposure(angles_df)

    # Add HIPE compliance info if available
    if metadata and 'hipe_filtering' in metadata:
        research_results['hipe_compliance'] = metadata['hipe_filtering']

        if metadata['hipe_filtering'].get('filtered_out', False):
            logger.warning(f"HIPE compliance: {metadata['hipe_filtering'].get('filter_reason', 'Unknown reason')}")

    # Log action levels if checking
    if args.check_action_levels and 'action_level_flags' in research_results:
        flags = research_results['action_level_flags']
        exceeded = [k for k, v in flags.items() if v]
        if exceeded:
            logger.warning(f"Action levels exceeded: {', '.join(exceeded)}")
        else:
            logger.info("All action levels within limits")

    return research_results


def save_research_metrics(research_results: Dict, output_dir: str, base_name: str):
    """
    Save research metrics to JSON file.

    Args:
        research_results: Research metrics dictionary
        output_dir: Output directory
        base_name: Base name for output file
    """
    if not research_results:
        return

    json_path = os.path.join(output_dir, f"{base_name}_research_metrics.json")

    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    with open(json_path, 'w') as f:
        json.dump(research_results, f, default=convert_to_serializable, indent=2)

    logger.info(f"Research metrics saved to {json_path}")


def save_results(results: Dict, output_dir: str, base_name: str, args, research_results: Dict = None):
    """
    Save analysis results to files.

    Args:
        results: Analysis results dictionary
        output_dir: Output directory
        base_name: Base name for output files
        args: Command line arguments
        research_results: Optional research metrics
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save main results as JSON
    json_path = os.path.join(output_dir, f"{base_name}_ergonomics_results.json")

    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    # Merge research results if provided
    if research_results:
        results['research_analysis'] = research_results

    with open(json_path, 'w') as f:
        json.dump(results, f, default=convert_to_serializable, indent=2)

    logger.info(f"Results saved to {json_path}")

    # Save summary as text file
    summary_path = os.path.join(output_dir, f"{base_name}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("ERGONOMIC ANALYSIS SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        # Metadata
        if 'metadata' in results:
            meta = results['metadata']
            f.write(f"Frames analyzed: {meta.get('num_frames', 0)}\n")
            f.write(f"Duration: {meta.get('duration_seconds', 0):.2f} seconds\n")
            f.write(f"Joints analyzed: {', '.join(meta.get('analyzed_joints', []))}\n\n")

        # HIPE compliance info
        if research_results and 'hipe_compliance' in research_results:
            hipe = research_results['hipe_compliance']
            f.write("HIPE STUDY COMPLIANCE\n")
            f.write("-" * 40 + "\n")
            if hipe.get('filtered_out', False):
                f.write(f"❌ EXCLUDED: {hipe.get('filter_reason', 'Unknown')}\n\n")
            else:
                f.write(f"✓ Duration: {hipe.get('duration_minutes', 0):.1f} minutes\n")
                if 'trimmed_duration_minutes' in hipe:
                    f.write(
                        f"✓ Analysis window: {hipe['trimmed_duration_minutes']:.1f} minutes (first {hipe.get('analysis_window_hours', 6)} hours)\n")
                f.write("\n")

        # Overall risk
        if 'overall_risk_score' in results:
            f.write(f"Overall Risk Score: {results['overall_risk_score']:.3f}\n\n")

        # NEW: Research metrics summary
        if research_results:
            f.write("RESEARCH METRICS\n")
            f.write("-" * 40 + "\n")

            if 'action_level_flags' in research_results:
                flags = research_results['action_level_flags']
                exceeded = [k for k, v in flags.items() if v]
                if exceeded:
                    f.write(f"Action levels exceeded: {len(exceeded)}\n")
                    for flag in exceeded:
                        f.write(f"  • {flag.replace('_', ' ').title()}\n")
                else:
                    f.write("All action levels within limits\n")

            # Arm elevation summary
            if 'arm_elevation' in research_results:
                arm_data = research_results['arm_elevation']
                f.write("\nArm Elevation (time above):\n")
                for joint, thresholds in arm_data.items():
                    f.write(f"  {joint}: >30°: {thresholds.get(30, 0):.1f}%, "
                            f">60°: {thresholds.get(60, 0):.1f}%\n")

            # Trunk flexion summary
            if 'trunk_flexion' in research_results:
                trunk_data = research_results['trunk_flexion']
                f.write("\nTrunk Flexion (time above):\n")
                for joint, thresholds in trunk_data.items():
                    f.write(f"  {joint}: >45°: {thresholds.get(45, 0):.1f}%\n")

            f.write("\n")

        # RULA
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            f.write("RULA ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Score: {rula.get('mean_score', 0):.2f}/7\n")
            f.write(f"Max Score: {rula.get('max_score', 0)}/7\n")
            f.write(f"Time Acceptable: {rula.get('time_acceptable', 0) * 100:.1f}%\n")
            f.write(f"Time Investigation: {rula.get('time_investigation', 0) * 100:.1f}%\n")
            f.write(f"Time Changes Needed: {rula.get('time_changes_needed', 0) * 100:.1f}%\n\n")

        # REBA
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            f.write("REBA ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Score: {reba.get('mean_score', 0):.2f}/15\n")
            f.write(f"Max Score: {reba.get('max_score', 0)}/15\n\n")

        # RAMP
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            f.write("RAMP ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Score: {ramp.get('mean_score', 0):.2f}/5\n")
            f.write(f"Max Score: {ramp.get('max_score', 0)}/5\n\n")

        # Top recommendations
        if 'recommendations' in results:
            f.write("TOP RECOMMENDATIONS\n")
            f.write("-" * 40 + "\n")
            for i, rec in enumerate(results['recommendations'][:5], 1):
                f.write(f"{i}. {rec}\n")

    logger.info(f"Summary saved to {summary_path}")

    # Save detailed scores if requested
    if args.save_detailed:
        detailed_path = os.path.join(output_dir, f"{base_name}_detailed_scores.csv")

        # Create DataFrame from detailed scores
        detailed_data = {}

        if 'rula_analysis' in results and 'detailed_scores' in results['rula_analysis']:
            rula_detailed = results['rula_analysis']['detailed_scores']
            detailed_data['rula_score'] = [d['total'] for d in rula_detailed]
            detailed_data['rula_table_a'] = [d['table_a'] for d in rula_detailed]
            detailed_data['rula_table_b'] = [d['table_b'] for d in rula_detailed]

        if 'reba_analysis' in results and 'detailed_scores' in results['reba_analysis']:
            reba_detailed = results['reba_analysis']['detailed_scores']
            detailed_data['reba_score'] = [d['total'] for d in reba_detailed]
            detailed_data['reba_group_a'] = [d['group_a'] for d in reba_detailed]
            detailed_data['reba_group_b'] = [d['group_b'] for d in reba_detailed]

        if 'ramp_analysis' in results and 'detailed_scores' in results['ramp_analysis']:
            ramp_detailed = results['ramp_analysis']['detailed_scores']
            detailed_data['ramp_score'] = [d['ramp_score'] for d in ramp_detailed]

        if detailed_data:
            detailed_df = pd.DataFrame(detailed_data)
            detailed_df.to_csv(detailed_path, index=False)
            logger.info(f"Detailed scores saved to {detailed_path}")


def generate_pdf_report(results: Dict, output_dir: str, base_name: str,
                        video_name: Optional[str], config: Dict, args):
    """
    Generate PDF report from results.

    Args:
        results: Analysis results
        output_dir: Output directory
        base_name: Base name for output file
        video_name: Original video name
        config: Configuration dictionary
        args: Command line arguments
    """
    try:
        # Ensure report sections include research metrics if requested
        if args.research_report or args.research_metrics:
            if 'report' not in config:
                config['report'] = {}
            if 'pdf' not in config['report']:
                config['report']['pdf'] = {}

            # Add research metrics to sections if not already present
            sections = config['report'].get('sections', [])
            if 'research_metrics' not in sections:
                sections.append('research_metrics')
                config['report']['sections'] = sections

        pdf_gen = PDFGenerator(config)
        pdf_path = pdf_gen.generate_report(
            results=results,
            output_path=output_dir,
            video_name=video_name or base_name
        )
        logger.info(f"PDF report generated: {pdf_path}")
    except Exception as e:
        logger.error(f"Failed to generate PDF report: {e}")


def main():
    """Main execution function."""
    args = parse_arguments()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Load configuration
        config = load_config(args.config)

        # Load calibration data if provided
        calibration_data = None
        if args.calibration_file:
            try:
                calibration_data = load_calibration(args.calibration_file)
                logger.info(f"Loaded calibration from {args.calibration_file}")

                # Add calibration info to config for later use
                if 'biomechanics' not in config:
                    config['biomechanics'] = {}
                config['biomechanics']['calibration_file'] = args.calibration_file

            except Exception as e:
                logger.error(f"Failed to load calibration file: {e}")
                # Continue without calibration

        # Load angle data
        df = load_angle_data(args.input)

        # Load metadata if HIPE compliance requested
        metadata = None
        if args.hipe_compliance:
            metadata = load_metadata(args.input)
            if metadata and 'hipe_filtering' in metadata:
                if metadata['hipe_filtering'].get('filtered_out', False):
                    logger.warning(
                        f"HIPE compliance: This file was excluded during angle calculation - {metadata['hipe_filtering'].get('filter_reason', 'Unknown')}")

        # Create output directory
        os.makedirs(args.output, exist_ok=True)

        # Get base name for output files
        base_name = os.path.splitext(os.path.basename(args.input))[0]

        # Configure and run analyzer
        analyzer = configure_analyzer(args.config, args, calibration_data)

        logger.info("Starting ergonomic analysis...")
        results = analyzer.analyze_angles_data(df)

        # Calculate research metrics if requested
        research_results = None
        if args.research_metrics:
            logger.info("Calculating research-aligned metrics...")
            research_results = calculate_research_metrics(df, args, config, metadata)

            # Save research metrics separately
            save_research_metrics(research_results, args.output, base_name)

        # Save results (includes merging research_results)
        save_results(results, args.output, base_name, args, research_results)

        # Generate PDF report if requested
        if args.generate_report:
            generate_pdf_report(
                results, args.output, base_name,
                args.video_name, config, args
            )

        # Print quick summary to console
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)

        if 'overall_risk_score' in results:
            print(f"Overall Risk Score: {results['overall_risk_score']:.3f}")

        if 'rula_analysis' in results:
            print(f"RULA Mean Score: {results['rula_analysis'].get('mean_score', 0):.2f}/7")

        if 'reba_analysis' in results:
            print(f"REBA Mean Score: {results['reba_analysis'].get('mean_score', 0):.2f}/15")

        if 'ramp_analysis' in results:
            print(f"RAMP Mean Score: {results['ramp_analysis'].get('mean_score', 0):.2f}/5")

        # Print HIPE compliance info
        if metadata and 'hipe_filtering' in metadata:
            hipe = metadata['hipe_filtering']
            if hipe.get('filtered_out', False):
                print(f"\n❌ HIPE EXCLUDED: {hipe.get('filter_reason', 'Unknown')}")
            else:
                print(f"\n✓ HIPE compliant: {hipe.get('duration_minutes', 0):.1f} minutes")
                if 'trimmed_duration_minutes' in hipe:
                    print(f"  Analysis window: {hipe['trimmed_duration_minutes']:.1f} minutes")

        # NEW: Print research metrics summary
        if research_results and 'action_level_flags' in research_results:
            flags = research_results['action_level_flags']
            exceeded = [k for k, v in flags.items() if v]
            if exceeded:
                print(f"\n⚠️ Action levels exceeded: {len(exceeded)}")
                for flag in exceeded:
                    print(f"  • {flag.replace('_', ' ').title()}")

        print(f"\nResults saved to: {args.output}")
        print("=" * 60)

    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()