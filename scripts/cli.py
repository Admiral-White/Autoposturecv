#!/usr/bin/env python3
"""
AutoPostureCV - Command Line Interface
Version: 2.0.0
Last Updated: 2026-03-18
----------------------------------------------------------------------
CHANGES IN THIS VERSION (2.0.0):
- ADDED: Modular framework architecture with HIPE, RULA, REBA, RAMP
- ADDED: Framework selection flags (--hipe, --rula, --reba, --ramp, --all-frameworks)
- ADDED: Framework-aware visualization and reporting
- ADDED: Annotated video generation with framework-specific overlays
- ADDED: Research exports for statistical analysis
- DEPRECATED: --research-metrics (use --hipe instead)
- All original functionality preserved with backward compatibility
----------------------------------------------------------------------

Command-line interface for AutoPostureCV providing access to all
functionality including pose estimation, analysis, visualization,
and posture calibration with modular framework support.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import cv2
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Core modules (existing)
from src.pose_estimator import PoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.utils import setup_logging, load_config, ensure_dir, load_calibration

# Framework modules (NEW)
from src.frameworks import FrameworkRegistry, BaseFramework
from src.frameworks import get_available_frameworks, create_framework
from src.orchestration.orchestrator import FrameworkOrchestrator
from src.visualization.framework_visualizer import FrameworkVisualizer
from src.video.annotator import VideoAnnotator
from src.reporting.hipe_reporter import HIPEReporter

# Existing reporters (kept for backward compatibility)
from src.reporter import PDFGenerator
from src.ramp_integration import RAMPReporter
from scripts.calibrate_posture import ZeroReferenceCalibrator

# ======================================================================
# CONFIGURATION
# ======================================================================
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'default.yaml'
DEFAULT_OUTPUT_DIR = Path(__file__).parent.parent / 'results'
CALIBRATION_DIR = Path(__file__).parent.parent / 'calibration_data'


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def get_enabled_frameworks(args) -> List[str]:
    """
    Determine which frameworks are enabled based on command line arguments.

    Args:
        args: Parsed command line arguments

    Returns:
        List of enabled framework names
    """
    enabled = []

    # Handle deprecated flag with warning
    if hasattr(args, 'research_metrics') and args.research_metrics:
        print("⚠️  WARNING: --research-metrics is deprecated. Use --hipe instead.")
        enabled.append('HIPE')

    # New framework selection flags
    framework_flags = {
        'hipe': 'HIPE',
        'rula': 'RULA',
        'reba': 'REBA',
        'ramp': 'RAMP',
        'wergonomics': 'WERGONOMICS'
    }

    for flag_name, framework_name in framework_flags.items():
        if hasattr(args, flag_name) and getattr(args, flag_name):
            enabled.append(framework_name)

    # Handle --all-frameworks flag
    if hasattr(args, 'all_frameworks') and args.all_frameworks:
        enabled = ['HIPE', 'RULA', 'REBA', 'RAMP', 'WERGONOMICS']
        print("📊 Enabling all frameworks: HIPE, RULA, REBA, RAMP, WERGONOMICS")

    # Default to HIPE-only if nothing specified and not using old flag
    if not enabled and not (hasattr(args, 'research_metrics') and args.research_metrics):
        enabled = ['HIPE']
        print("ℹ️  No frameworks specified, defaulting to HIPE-only")

    return enabled


def setup_output_directories(base_dir: Path, video_name: str) -> Dict[str, Path]:
    """
    Create and return all output directories.

    Args:
        base_dir: Base output directory
        video_name: Video name for subdirectory

    Returns:
        Dictionary of output directory paths
    """
    video_output = base_dir / video_name
    ensure_dir(video_output)

    dirs = {
        'root': video_output,
        'figures': video_output / 'figures',
        'reports': video_output / 'reports',
        'research': video_output / 'research',
        'data': video_output
    }

    for dir_path in dirs.values():
        ensure_dir(dir_path)

    return dirs


def print_framework_summary(enabled_frameworks: List[str], results: Dict[str, Any]) -> None:
    """
    Print a summary of framework results.

    Args:
        enabled_frameworks: List of enabled frameworks
        results: Combined results from orchestrator
    """
    print(f"\n{'=' * 60}")
    print("📊 FRAMEWORK RESULTS SUMMARY")
    print(f"{'=' * 60}")

    for fw_name in enabled_frameworks:
        if fw_name not in results.get('frameworks', {}):
            continue

        fw_result = results['frameworks'][fw_name]
        print(f"\n{fw_name}:")

        if fw_name == 'HIPE':
            metrics = fw_result.get('metrics', {})
            action_levels = fw_result.get('action_levels', {})

            # Arm elevation summary
            arm_data = metrics.get('arm_elevation', {})
            if arm_data:
                first_joint = list(arm_data.keys())[0]
                print(f"  • Arm >60°: {arm_data[first_joint].get(60, 0):.1f}%")

            # Trunk flexion summary
            trunk_data = metrics.get('trunk_flexion', {})
            if trunk_data:
                print(f"  • Trunk >45°: {trunk_data.get(45, 0):.1f}%")

            # Action levels
            exceeded = [k for k, v in action_levels.items() if v]
            if exceeded:
                print(f"  • ⚠️ Action levels exceeded: {len(exceeded)}")
            else:
                print(f"  • ✓ All action levels within limits")

        elif fw_name == 'RULA':
            metrics = fw_result.get('metrics', {})
            print(f"  • Mean score: {metrics.get('mean_score', 0):.1f}/7")
            print(f"  • Changes needed: {metrics.get('time_changes_needed', 0) * 100:.1f}%")

        elif fw_name == 'REBA':
            metrics = fw_result.get('metrics', {})
            print(f"  • Mean score: {metrics.get('mean_score', 0):.1f}/15")

        elif fw_name == 'RAMP':
            metrics = fw_result.get('metrics', {})
            time_by_risk = fw_result.get('time_by_risk_level', {})
            print(f"  • Mean score: {metrics.get('mean_score', 0):.1f}/5")
            print(f"  • Urgent action: {time_by_risk.get('urgent_action', 0) * 100:.1f}%")


# ======================================================================
# COMMAND IMPLEMENTATIONS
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


def execute_analyze(args, config, logger):
    """Execute analyze command with modular framework support."""
    from src.pose_estimator import PoseEstimator
    from src.biomechanics import BiomechanicsCalculator
    from src.orchestration.orchestrator import FrameworkOrchestrator

    print(f"\n{'=' * 60}")
    print(f"🔬 AutoPostureCV Analysis v2.0")
    print(f"{'=' * 60}")

    # Get enabled frameworks
    enabled_frameworks = get_enabled_frameworks(args)
    print(f"📊 Enabled frameworks: {', '.join(enabled_frameworks)}")

    # Validate inputs
    video_path = Path(args.video)
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        return 1

    # Setup output directories
    output_base = Path(args.output)
    dirs = setup_output_directories(output_base, video_path.stem)

    logger.info(f"Analyzing video: {video_path}")
    logger.info(f"Output directory: {dirs['root']}")

    # Load configuration
    config = load_config(args.config)

    # Load calibration if provided
    calibration_data = None
    if args.calibration_file:
        cal_path = Path(args.calibration_file)
        if not cal_path.exists():
            logger.error(f"Calibration file not found: {cal_path}")
            return 1
        calibration_data = load_calibration(str(cal_path))
        print(f"✅ Loaded calibration: {cal_path.name}")

    # Initialize components
    pose_estimator = PoseEstimator(args.config)
    biomechanics = BiomechanicsCalculator(config)

    # Apply calibration if requested
    if calibration_data and args.apply_calibration:
        biomechanics.set_calibration(calibration_data)
        logger.info("Calibration will be applied to angles")

    # Step 1: Extract poses
    print(f"\n🎯 Step 1: Extracting poses...")
    frame_results = pose_estimator.process_video(
        str(video_path),
        apply_calibration=args.apply_calibration,
        frame_step=args.frame_step
    )

    if not frame_results:
        logger.error("No poses detected in video")
        return 1

    logger.info(f"✅ Processed {len(frame_results)} frames")

    # Step 2: Calculate angles
    print(f"\n📐 Step 2: Calculating angles...")
    angles_df = biomechanics.calculate_angles_from_poses(frame_results)

    # Add this temporary debugging code:

    print("\n🔍 DEBUG: Available angles:")
    angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]
    for col in sorted(angle_cols):
        print(f"  • {col}")
    print(f"Total angle columns: {len(angle_cols)}")

    # Check if HIPE required angles are present
    hipe_required = [
        'left_elbow_angle',
        'right_elbow_angle',
        'left_shoulder_abduction_angle',
        'right_shoulder_abduction_angle',
        'trunk_angle'
    ]

    print("\n🔍 DEBUG: Checking HIPE required angles:")
    missing = []
    for req in hipe_required:
        if req in angle_cols:
            print(f"  ✅ {req}")
        else:
            print(f"  ❌ {req}")
            missing.append(req)

    if missing:
        print(f"\n⚠️  WARNING: HIPE missing required angles: {missing}")

    # phase two debugging
    print("\n🔍 DEBUG: Available angles after calculation:")
    angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]
    for col in sorted(angle_cols):
        print(f"  • {col}")

    if 'trunk_angle' in angle_cols:
        print("✅ SUCCESS: trunk_angle is present!")
        # Show sample values
        sample_values = angles_df['trunk_angle'].head(3).values
        print(f"   Sample trunk_angle values: {sample_values}")
    else:
        print("❌ FAILED: trunk_angle still missing")
        print("Check biomechanics.py logs for detailed info")

    # end of temporary debugging code

    if angles_df.empty:
        logger.error("No angle data calculated")
        return 1

    # Add timestamp if not present
    if 'timestamp' not in angles_df.columns:
        fps = config.get('system', {}).get('fps', 30)
        angles_df['timestamp'] = angles_df.index / fps

    logger.info(f"✅ Calculated {len([c for c in angles_df.columns if '_angle' in c])} joint angles")

    # Save raw angles (always)
    angles_file = dirs['data'] / f"{video_path.stem}_angles.csv"
    angles_df.to_csv(angles_file, index=False)
    logger.info(f"💾 Saved angle data to: {angles_file}")

    # Step 3: Run framework analyses
    print(f"\n⚙️ Step 3: Running framework analyses...")
    orchestrator = FrameworkOrchestrator(args.config)
    orchestrator.set_enabled_frameworks(enabled_frameworks)

    # Prepare metadata
    metadata = {
        'fps': config.get('system', {}).get('fps', 30),
        'calibration_applied': args.apply_calibration,
        'calibration_file': str(cal_path) if calibration_data else None,
        'task': args.task,
        'video_name': video_path.stem
    }

    results = orchestrator.run_analysis(
        angles_df=angles_df,
        output_dir=str(dirs['root']),
        video_name=video_path.stem,
        metadata=metadata
    )

    # Step 4: Generate visualizations
    if args.visualize:
        print(f"\n🎨 Step 4: Generating visualizations...")
        visualizer = FrameworkVisualizer(str(dirs['figures']), dpi=300)
        visualizer.generate_all(
            results=results,
            enabled_frameworks=enabled_frameworks,
            angles_df=angles_df
        )
        # ===== ADD THIS DEBUG CODE =====
        print("\n🔍 VISUALIZATION DEBUG:")
        print(f"  Enabled frameworks: {enabled_frameworks}")
        print(f"  Results keys: {list(results.keys())}")
        if 'frameworks' in results:
            print(f"  Frameworks in results: {list(results['frameworks'].keys())}")
            if 'HIPE' in results['frameworks']:
                hipe_results = results['frameworks']['HIPE']
                print(f"  HIPE metrics keys: {list(hipe_results.get('metrics', {}).keys())}")

        print(f"  Files generated: {len(visualizer.generated_files)}")
        for f in visualizer.generated_files:
            print(f"    • {Path(f).name}")
        # end of debug code

        logger.info(f"✅ Visualizations saved to: {dirs['figures']}")

    # Step 5: Create annotated video
    print(f"\n🎥 Step 5: Creating annotated video...")
    try:
        # Try to load pose data for skeleton overlay
        pose_df = None
        pose_file = dirs['data'] / f"{video_path.stem}_poses.csv"
        if pose_file.exists():
            pose_df = pd.read_csv(pose_file)

        annotator = VideoAnnotator(str(dirs['root']))
        video_output = annotator.annotate_video(
            video_path=str(video_path),
            angles_df=angles_df,
            results=results,
            enabled_frameworks=enabled_frameworks,
            pose_data=pose_df
        )
        logger.info(f"✅ Annotated video saved to: {video_output}")
    except Exception as e:
        logger.error(f"❌ Video annotation failed: {e}")
        logger.warning("Continuing without annotated video...")

    # Step 6: Generate reports
    print(f"\n📄 Step 6: Generating reports...")

    # Generate HIPE report if enabled
    if 'HIPE' in enabled_frameworks and 'HIPE' in results.get('frameworks', {}):
        try:
            reporter = HIPEReporter(str(dirs['reports']))
            report_path = reporter.generate_report(
                hipe_results=results['frameworks']['HIPE'],
                subject_id=video_path.stem,
                figures_dir=str(dirs['figures']) if args.visualize else None
            )
            logger.info(f"✅ HIPE report saved to: {report_path}")
        except Exception as e:
            logger.error(f"❌ HIPE report generation failed: {e}")

    # Generate Wergonomics report if enabled
    if 'WERGONOMICS' in enabled_frameworks and 'WERGONOMICS' in results.get('frameworks', {}):
        try:
            from src.reporting.wergonomics_reporter import WergonomicsReporter
            reporter = WergonomicsReporter(str(dirs['reports']))
            report_path = reporter.generate_report(
                werg_results=results['frameworks']['WERGONOMICS'],
                subject_id=video_path.stem,
                figures_dir=str(dirs['figures']) if args.visualize else None
            )
            logger.info(f"✅ Wergonomics report saved to: {report_path}")
        except Exception as e:
            logger.error(f"❌ Wergonomics report generation failed: {e}")

    # Generate RAMP report if requested (backward compatibility)
    if args.ramp_report:
        try:
            ramp_reporter = RAMPReporter(config)
            report_file = dirs['reports'] / f"{video_path.stem}_RAMP_report.pdf"
            ramp_reporter.generate_ramp_report(
                results.get('frameworks', {}).get('RAMP', {}),
                angles_df,
                str(report_file)
            )
            logger.info(f"✅ RAMP report saved to: {report_file}")
        except Exception as e:
            logger.error(f"❌ RAMP report generation failed: {e}")

    # Export research data for statistical analysis
    if 'HIPE' in enabled_frameworks or 'WERGONOMICS' in enabled_frameworks:
        orchestrator.export_for_statistics(str(dirs['root']))
        logger.info(f"📊 Research exports saved to: {dirs['research']}")

    # Print comprehensive summary
    print_framework_summary(enabled_frameworks, results)

    # Final output summary
    print(f"\n{'=' * 60}")
    print("✅ ANALYSIS COMPLETE - OUTPUT SUMMARY")
    print(f"{'=' * 60}")
    print(f"📁 Output directory: {dirs['root']}")
    print(f"\n📄 Generated files:")
    print(f"   ├── {video_path.stem}_angles.csv")
    for fw in enabled_frameworks:
        print(f"   ├── {video_path.stem}_{fw.lower()}_results.json")
    if args.visualize:
        print(f"   ├── figures/ ({len(visualizer.generated_files)} files)")
    print(f"   ├── annotated.mp4")
    print(f"   └── reports/ (PDF reports)")

    return 0


def execute_batch(args, config, logger):
    """Execute batch processing command with framework support."""
    from pathlib import Path
    import subprocess

    input_dir = Path(args.input)
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return 1

    # Find video files
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    video_files = []

    if args.recursive:
        for ext in video_extensions:
            video_files.extend(input_dir.rglob(f'*{ext}'))
    else:
        for ext in video_extensions:
            video_files.extend(input_dir.glob(f'*{ext}'))

    if not video_files:
        logger.error(f"No video files found in {input_dir}")
        return 1

    logger.info(f"Found {len(video_files)} video files to process")

    # Determine enabled frameworks for batch
    enabled_frameworks = get_enabled_frameworks(args)
    framework_args = [f"--{fw.lower()}" for fw in enabled_frameworks]

    # Process each video
    success_count = 0
    results = []

    for video_file in video_files:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing: {video_file.name}")
        logger.info(f"{'=' * 60}")

        try:
            # Build command for this video
            cmd = [
                      sys.executable, __file__,
                      'analyze',
                      '--video', str(video_file),
                      '--output', args.output,
                      '--config', args.config or str(DEFAULT_CONFIG_PATH)
                  ] + framework_args

            # Add optional flags
            if args.recursive:
                cmd.append('--verbose')

            # Run analysis
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode == 0:
                success_count += 1
                results.append({
                    'video': video_file.name,
                    'status': 'success',
                    'frameworks': enabled_frameworks
                })
                logger.info(f"✅ Successfully processed: {video_file.name}")
            else:
                logger.error(f"❌ Failed to process: {video_file.name}")
                logger.error(result.stderr)
                results.append({
                    'video': video_file.name,
                    'status': 'failed',
                    'error': result.stderr[:200]
                })

        except Exception as e:
            logger.error(f"❌ Error processing {video_file.name}: {e}")
            results.append({
                'video': video_file.name,
                'status': 'failed',
                'error': str(e)
            })

    # Save batch summary
    summary_file = Path(args.output) / 'batch_summary.json'
    with open(summary_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_videos': len(video_files),
            'successful': success_count,
            'failed': len(video_files) - success_count,
            'frameworks_used': enabled_frameworks,
            'results': results
        }, f, indent=2, default=str)

    logger.info(f"\n{'=' * 60}")
    logger.info(f"📊 BATCH PROCESSING COMPLETE")
    logger.info(f"{'=' * 60}")
    logger.info(f"Total videos: {len(video_files)}")
    logger.info(f"Successful: {success_count}")
    logger.info(f"Failed: {len(video_files) - success_count}")
    logger.info(f"Summary saved to: {summary_file}")

    return 0 if success_count == len(video_files) else 1


def execute_visualize(args, config, logger):
    """Execute visualization command with framework support."""
    from src.visualization.framework_visualizer import FrameworkVisualizer

    data_file = Path(args.data)
    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        return 1

    # Load results
    with open(data_file, 'r') as f:
        results = json.load(f)

    # Load angles data if available
    angles_df = None
    angles_file = data_file.parent / (data_file.stem.replace('_analysis_results', '_angles.csv'))
    if angles_file.exists():
        try:
            angles_df = pd.read_csv(angles_file)
            logger.info(f"Loaded angles data from {angles_file}")
        except Exception as e:
            logger.warning(f"Could not load angles data: {e}")

    # Determine which frameworks to visualize
    if 'ALL' in args.frameworks:
        frameworks = list(results.get('frameworks', {}).keys())
    else:
        frameworks = [fw for fw in args.frameworks if fw in results.get('frameworks', {})]

    if not frameworks:
        logger.error("No framework data found in results file")
        return 1

    # Create output directory
    output_dir = Path(args.output)
    ensure_dir(output_dir)

    # Generate visualizations
    visualizer = FrameworkVisualizer(str(output_dir), dpi=300)
    generated = visualizer.generate_all(
        results=results,
        enabled_frameworks=frameworks,
        angles_df=angles_df
    )

    logger.info(f"✅ Generated {len(generated)} visualizations in {output_dir}")
    return 0


def execute_report(args, config, logger):
    """Execute report generation command with framework support."""
    from src.reporting.hipe_reporter import HIPEReporter
    from src.reporting.wergonomics_reporter import WergonomicsReporter

    data_file = Path(args.data)
    if not data_file.exists():
        logger.error(f"Data file not found: {data_file}")
        return 1

    # Load results
    with open(data_file, 'r') as f:
        results = json.load(f)

    output_path = Path(args.output)
    ensure_dir(output_path.parent)

    # Generate framework-specific report
    if args.framework == 'HIPE':
        if 'HIPE' not in results.get('frameworks', {}):
            logger.error("No HIPE data found in results")
            return 1

        reporter = HIPEReporter(str(output_path.parent))
        report_file = reporter.generate_report(
            hipe_results=results['frameworks']['HIPE'],
            subject_id=data_file.stem.replace('_analysis_results', ''),
            figures_dir=args.figures
        )
        logger.info(f"✅ HIPE report saved to: {report_file}")

    elif args.framework == 'WERGONOMICS':
        if 'WERGONOMICS' not in results.get('frameworks', {}):
            logger.error("No Wergonomics data found in results")
            return 1

        reporter = WergonomicsReporter(str(output_path.parent))
        report_file = reporter.generate_report(
            werg_results=results['frameworks']['WERGONOMICS'],
            subject_id=data_file.stem.replace('_analysis_results', ''),
            figures_dir=args.figures
        )
        logger.info(f"✅ Wergonomics report saved to: {report_file}")

    elif args.framework == 'RAMP':
        # Backward compatibility
        reporter = RAMPReporter(config)
        reporter.generate_ramp_report(results, output_path=str(output_path))
        logger.info(f"✅ RAMP report saved to: {output_path}")

    # elif args.framework == 'combined':
    #     # Generate combined report with all frameworks
    #     from src.reporting.framework_reporter import FrameworkReporter
    #     reporter = FrameworkReporter(str(output_path.parent))
    #     report_file = reporter.generate_combined_report(
    #         results=results,
    #         output_file=output_path.name,
    #         figures_dir=args.figures
    #     )
    #     logger.info(f"✅ Combined report saved to: {report_file}")

    elif args.framework == 'combined':
        # Generate combined report with all frameworks
        from src.reporting.framework_reporter import FrameworkReporter
        reporter = FrameworkReporter(str(output_path.parent))
        report_file = reporter.generate_combined_report(
            results=results,
            output_file=output_path.name,
            subject_id=data_file.stem.replace('_analysis_results', ''),
            figures_dir=args.figures
        )

    else:
        # Default to standard PDF (backward compatibility)
        reporter = PDFGenerator(config)
        reporter.generate_report(results, output_path=str(output_path))
        logger.info(f"✅ Standard report saved to: {output_path}")

    return 0


# ======================================================================
# MAIN CLI
# ======================================================================

def create_parser():
    """Create argument parser with all commands and options."""
    parser = argparse.ArgumentParser(
        description='AutoPostureCV - Automated Posture Analysis with Computer Vision',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:
  # HIPE-only analysis (research focus)
  python scripts/cli.py analyze --video work.mp4 --hipe --visualize

  # Multiple frameworks
  python scripts/cli.py analyze --video work.mp4 --hipe --rula --reba

  # All frameworks with calibration
  python scripts/cli.py analyze --video work.mp4 --all-frameworks \\
      --calibration-file cal.json --apply-calibration --visualize

  # Batch processing
  python scripts/cli.py batch --input videos/ --hipe --rula

  # Generate HIPE report from existing results
  python scripts/cli.py report --data results.json --framework HIPE --figures figures/
        """
    )

    parser.add_argument('--config', type=str, default=str(DEFAULT_CONFIG_PATH),
                        help='Path to configuration file')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose output')

    subparsers = parser.add_subparsers(dest='command', required=True,
                                       help='Command to execute')

    # ==================================================================
    # CALIBRATE COMMAND
    # ==================================================================
    cal_parser = subparsers.add_parser('calibrate',
                                       help='Calibrate zero-reference posture',
                                       description="Calibrate zero-reference posture for a subject")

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
    # ANALYZE COMMAND (Enhanced with framework selection)
    # ==================================================================
    analyze_parser = subparsers.add_parser('analyze', help='Analyze a single video')

    # Required arguments
    analyze_parser.add_argument('--video', required=True, type=str,
                                help='Path to input video file')
    analyze_parser.add_argument('--output', '-o', type=str, default=str(DEFAULT_OUTPUT_DIR),
                                help='Output directory')

    # Framework selection (NEW)
    framework_group = analyze_parser.add_argument_group('Framework Selection')
    framework_group.add_argument('--hipe', action='store_true',
                                 help='Enable HIPE research metrics (default)')
    framework_group.add_argument('--rula', action='store_true',
                                 help='Enable RULA assessment')
    framework_group.add_argument('--reba', action='store_true',
                                 help='Enable REBA assessment')
    framework_group.add_argument('--ramp', action='store_true',
                                 help='Enable RAMP assessment')
    framework_group.add_argument('--wergonomics', action='store_true',
                                 help='Enable Wergonomics industry compliance')
    framework_group.add_argument('--all-frameworks', action='store_true',
                                 help='Enable all frameworks (HIPE, RULA, REBA, RAMP, WERGONOMICS)')

    # Backward compatibility
    framework_group.add_argument('--research-metrics', action='store_true',
                                 help='[DEPRECATED] Use --hipe instead')

    # Analysis options
    analyze_parser.add_argument('--task', type=str, default='unknown',
                                help='Task description for report')
    analyze_parser.add_argument('--frame-step', type=int, default=1,
                                help='Process every Nth frame (default: 1)')

    # Calibration options
    analyze_parser.add_argument('--calibration-file', type=str,
                                help='Path to calibration file for zero-reference posture')
    analyze_parser.add_argument('--apply-calibration', action='store_true',
                                help='Apply calibration to angles (requires --calibration-file)')

    # Output options
    analyze_parser.add_argument('--visualize', action='store_true',
                                help='Generate visualizations')
    analyze_parser.add_argument('--ramp-report', action='store_true',
                                help='Generate RAMP-compliant report (backward compatibility)')

    # ==================================================================
    # BATCH COMMAND (Enhanced)
    # ==================================================================
    batch_parser = subparsers.add_parser('batch', help='Batch process multiple videos')

    batch_parser.add_argument('--input', '-i', required=True, type=str,
                              help='Input directory containing videos')
    batch_parser.add_argument('--output', '-o', type=str, default=str(DEFAULT_OUTPUT_DIR),
                              help='Output directory')
    batch_parser.add_argument('--recursive', action='store_true',
                              help='Search recursively for videos')

    # Framework selection for batch
    batch_parser.add_argument('--hipe', action='store_true', help='Enable HIPE metrics')
    batch_parser.add_argument('--rula', action='store_true', help='Enable RULA')
    batch_parser.add_argument('--reba', action='store_true', help='Enable REBA')
    batch_parser.add_argument('--ramp', action='store_true', help='Enable RAMP')
    batch_parser.add_argument('--wergonomics', action='store_true', help='Enable Wergonomics')
    batch_parser.add_argument('--all-frameworks', action='store_true',
                              help='Enable all frameworks')

    # ==================================================================
    # VISUALIZE COMMAND (Enhanced)
    # ==================================================================
    viz_parser = subparsers.add_parser('visualize',
                                       help='Generate visualizations from existing results')

    viz_parser.add_argument('--data', required=True, type=str,
                            help='Path to analysis results JSON file')
    viz_parser.add_argument('--output', '-o', type=str, default='./figures',
                            help='Output directory for figures')
    viz_parser.add_argument('--frameworks', nargs='+',
                            choices=['HIPE', 'RULA', 'REBA', 'RAMP', 'WERGONOMICS', 'ALL'],
                            default=['ALL'], help='Frameworks to visualize')

    # ==================================================================
    # REPORT COMMAND (Enhanced)
    # ==================================================================
    report_parser = subparsers.add_parser('report', help='Generate PDF report from results')

    report_parser.add_argument('--data', required=True, type=str,
                               help='Path to analysis results JSON file')
    report_parser.add_argument('--output', '-o', type=str, default='report.pdf',
                               help='Output PDF file path')
    report_parser.add_argument('--framework', choices=['HIPE', 'RAMP', 'WERGONOMICS', 'combined', 'standard'],
                               default='standard', help='Framework to report')
    report_parser.add_argument('--figures', type=str,
                               help='Directory containing figures to include')

    return parser


def main():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger('cli')

    # Load configuration
    config = load_config(args.config)

    # Log available frameworks
    logger.debug(f"Available frameworks: {get_available_frameworks()}")

    # Execute command
    commands = {
        'calibrate': execute_calibrate,
        'analyze': execute_analyze,
        'batch': execute_batch,
        'visualize': execute_visualize,
        'report': execute_report
    }

    if args.command in commands:
        return commands[args.command](args, config, logger)
    else:
        logger.error(f"Unknown command: {args.command}")
        return 1


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == '__main__':
    sys.exit(main())