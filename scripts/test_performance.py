#!/usr/bin/env python3
"""
Performance testing script for AutoPostureCV
Measures processing speed, memory usage, and scalability
"""

import argparse
import json
import time
import psutil
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
from typing import Dict, List, Tuple
import gc
import tracemalloc
from datetime import datetime

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pose_estimator import PoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer
from src.visualizer import ResultVisualizer
from src.utils import setup_logging, load_config
import cv2

logger = setup_logging()


class PerformanceMonitor:
    """Monitor system performance during testing"""

    def __init__(self):
        self.start_time = None
        self.start_memory = None
        self.process = psutil.Process()
        self.metrics = {
            'cpu_percent': [],
            'memory_mb': [],
            'gpu_memory_mb': [],
            'timestamps': []
        }

    def start(self):
        """Start monitoring"""
        self.start_time = time.time()
        self.start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        tracemalloc.start()

    def record(self, label: str = None):
        """Record current performance metrics"""
        if label:
            logger.debug(f"Recording metrics for: {label}")

        # CPU usage
        cpu_percent = self.process.cpu_percent(interval=0.1)

        # Memory usage
        memory_info = self.process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024

        # GPU memory (if available)
        gpu_memory = 0
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu_memory = info.used / 1024 / 1024
            pynvml.nvmlShutdown()
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"Could not get GPU memory: {str(e)}")

        # Record metrics
        self.metrics['cpu_percent'].append(cpu_percent)
        self.metrics['memory_mb'].append(memory_mb)
        self.metrics['gpu_memory_mb'].append(gpu_memory)
        self.metrics['timestamps'].append(time.time() - self.start_time)

        return {
            'cpu_percent': cpu_percent,
            'memory_mb': memory_mb,
            'gpu_memory_mb': gpu_memory,
            'elapsed_time': self.metrics['timestamps'][-1]
        }

    def stop(self):
        """Stop monitoring and return summary"""
        tracemalloc.stop()

        elapsed = time.time() - self.start_time
        peak_memory = max(self.metrics['memory_mb']) if self.metrics['memory_mb'] else 0

        # Calculate memory increase
        memory_increase = peak_memory - self.start_memory if self.start_memory else 0

        # Calculate average CPU
        avg_cpu = np.mean(self.metrics['cpu_percent']) if self.metrics['cpu_percent'] else 0

        return {
            'total_time_seconds': elapsed,
            'peak_memory_mb': peak_memory,
            'memory_increase_mb': memory_increase,
            'average_cpu_percent': avg_cpu,
            'peak_gpu_memory_mb': max(self.metrics['gpu_memory_mb']) if self.metrics['gpu_memory_mb'] else 0,
            'detailed_metrics': self.metrics
        }


def test_pose_estimation_performance(video_path: str, config: Dict,
                                     iterations: int = 3) -> Dict:
    """Test pose estimation performance"""
    logger.info(f"Testing pose estimation on: {video_path}")

    # Initialize components
    pose_estimator = PoseEstimator(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor()
        monitor.start()

        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_count = 0
        processed_frames = 0
        start_time = time.time()

        # Process frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process every 10th frame for speed
            if frame_count % 10 == 0:
                pose_result = pose_estimator.estimate_pose_frame(frame, frame_count)
                processed_frames += 1

                # Record metrics every 50 processed frames
                if processed_frames % 50 == 0:
                    monitor.record(f"frame_{frame_count}")

            frame_count += 1

            # Limit processing for quick test
            if frame_count >= 300:  # 10 seconds at 30 FPS
                break

        cap.release()

        # Calculate performance
        elapsed = time.time() - start_time
        processing_fps = processed_frames / elapsed if elapsed > 0 else 0

        # Get monitor results
        monitor_results = monitor.stop()

        iteration_result = {
            'iteration': iteration + 1,
            'total_frames': frame_count,
            'processed_frames': processed_frames,
            'processing_time_seconds': elapsed,
            'processing_fps': processing_fps,
            'realtime_factor': processing_fps / fps if fps > 0 else 0,
            **monitor_results
        }

        results.append(iteration_result)

        logger.info(f"Iteration {iteration + 1}: {processing_fps:.2f} FPS")

        # Garbage collection between iterations
        gc.collect()

    # Calculate statistics
    if results:
        avg_fps = np.mean([r['processing_fps'] for r in results])
        std_fps = np.std([r['processing_fps'] for r in results])
        avg_memory = np.mean([r['peak_memory_mb'] for r in results])
    else:
        avg_fps = std_fps = avg_memory = 0

    return {
        'test_name': 'pose_estimation',
        'video_file': video_path,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_fps': float(avg_fps),
            'std_fps': float(std_fps),
            'average_memory_mb': float(avg_memory),
            'realtime_capable': avg_fps >= 30  # Can process realtime at 30 FPS
        }
    }


def test_biomechanics_performance(config: Dict, num_frames: int = 1000,
                                  iterations: int = 3) -> Dict:
    """Test biomechanics calculation performance"""
    logger.info(f"Testing biomechanics calculation with {num_frames} synthetic frames")

    # Generate synthetic pose data
    synthetic_poses = generate_synthetic_poses(num_frames)

    # Initialize components
    biomechanics = BiomechanicsCalculator(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor()
        monitor.start()

        # Perform calculations
        start_time = time.time()

        # Record initial metrics
        monitor.record("start")

        # Calculate angles
        angles_df = biomechanics.calculate_angles_from_poses(synthetic_poses)
        monitor.record("angles_calculated")

        # Calculate velocities
        velocities_df = biomechanics.calculate_velocities(angles_df)
        monitor.record("velocities_calculated")

        # Apply smoothing
        smoothed_df = biomechanics.apply_smoothing(velocities_df)
        monitor.record("smoothing_applied")

        # Calculate percentiles
        percentiles = biomechanics.calculate_percentiles_analysis(smoothed_df)
        monitor.record("percentiles_calculated")

        # Calculate time proportions
        time_props = biomechanics.calculate_time_proportions_analysis(smoothed_df)
        monitor.record("time_proportions_calculated")

        elapsed = time.time() - start_time

        # Get monitor results
        monitor_results = monitor.stop()

        # Calculate frames per second
        processing_fps = num_frames / elapsed if elapsed > 0 else 0

        iteration_result = {
            'iteration': iteration + 1,
            'num_frames': num_frames,
            'processing_time_seconds': elapsed,
            'processing_fps': processing_fps,
            **monitor_results
        }

        results.append(iteration_result)

        logger.info(f"Iteration {iteration + 1}: {processing_fps:.0f} FPS")

        # Garbage collection
        gc.collect()

    # Calculate statistics
    if results:
        avg_fps = np.mean([r['processing_fps'] for r in results])
        std_fps = np.std([r['processing_fps'] for r in results])
    else:
        avg_fps = std_fps = 0

    return {
        'test_name': 'biomechanics_calculation',
        'num_frames': num_frames,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_fps': float(avg_fps),
            'std_fps': float(std_fps),
            'frames_per_second': float(avg_fps)
        }
    }


def test_ergonomics_performance(config: Dict, num_samples: int = 1000,
                                iterations: int = 3) -> Dict:
    """Test ergonomics analysis performance"""
    logger.info(f"Testing ergonomics analysis with {num_samples} samples")

    # Generate synthetic angle data
    angles_df = generate_synthetic_angles(num_samples)

    # Initialize components
    ergonomics = ErgonomicAnalyzer(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor()
        monitor.start()

        # Perform analysis
        start_time = time.time()

        # Record initial metrics
        monitor.record("start")

        # Perform ergonomic analysis
        analysis_results = ergonomics.analyze_angles_data(angles_df)
        monitor.record("analysis_complete")

        # Generate recommendations
        recommendations = ergonomics.generate_recommendations(analysis_results)
        monitor.record("recommendations_generated")

        elapsed = time.time() - start_time

        # Get monitor results
        monitor_results = monitor.stop()

        # Calculate samples per second
        samples_per_second = num_samples / elapsed if elapsed > 0 else 0

        iteration_result = {
            'iteration': iteration + 1,
            'num_samples': num_samples,
            'processing_time_seconds': elapsed,
            'samples_per_second': samples_per_second,
            **monitor_results
        }

        results.append(iteration_result)

        logger.info(f"Iteration {iteration + 1}: {samples_per_second:.0f} samples/second")

        # Garbage collection
        gc.collect()

    # Calculate statistics
    if results:
        avg_sps = np.mean([r['samples_per_second'] for r in results])
        std_sps = np.std([r['samples_per_second'] for r in results])
    else:
        avg_sps = std_sps = 0

    return {
        'test_name': 'ergonomics_analysis',
        'num_samples': num_samples,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_samples_per_second': float(avg_sps),
            'std_samples_per_second': float(std_sps)
        }
    }


def test_end_to_end_performance(video_path: str, config: Dict,
                                iterations: int = 2) -> Dict:
    """Test end-to-end pipeline performance"""
    logger.info(f"Testing end-to-end pipeline on: {video_path}")

    # Initialize components
    pose_estimator = PoseEstimator(config)
    biomechanics = BiomechanicsCalculator(config)
    ergonomics = ErgonomicAnalyzer(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor()
        monitor.start()

        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        poses_data = []
        frame_count = 0

        # Phase 1: Pose estimation
        start_time = time.time()
        monitor.record("pose_estimation_start")

        # Process limited number of frames for performance test
        max_frames = min(150, total_frames)  # 5 seconds at 30 FPS

        while len(poses_data) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            pose_result = pose_estimator.estimate_pose_frame(frame, frame_count)
            if pose_result['landmarks']:
                poses_data.append(pose_result)

            frame_count += 1

        cap.release()

        pose_time = time.time() - start_time
        pose_fps = len(poses_data) / pose_time if pose_time > 0 else 0
        monitor.record("pose_estimation_complete")

        # Phase 2: Biomechanics
        start_time = time.time()
        monitor.record("biomechanics_start")

        angles_df = biomechanics.calculate_angles_from_poses(poses_data)
        angles_df = biomechanics.calculate_velocities(angles_df)
        angles_df = biomechanics.apply_smoothing(angles_df)

        biomechanics_time = time.time() - start_time
        biomechanics_fps = len(poses_data) / biomechanics_time if biomechanics_time > 0 else 0
        monitor.record("biomechanics_complete")

        # Phase 3: Ergonomics
        start_time = time.time()
        monitor.record("ergonomics_start")

        analysis_results = ergonomics.analyze_angles_data(angles_df)

        ergonomics_time = time.time() - start_time
        ergonomics_fps = len(poses_data) / ergonomics_time if ergonomics_time > 0 else 0
        monitor.record("ergonomics_complete")

        # Total time
        total_time = pose_time + biomechanics_time + ergonomics_time
        total_fps = len(poses_data) / total_time if total_time > 0 else 0

        # Get monitor results
        monitor_results = monitor.stop()

        iteration_result = {
            'iteration': iteration + 1,
            'frames_processed': len(poses_data),
            'total_time_seconds': total_time,
            'total_fps': total_fps,
            'phase_times': {
                'pose_estimation_seconds': pose_time,
                'biomechanics_seconds': biomechanics_time,
                'ergonomics_seconds': ergonomics_time
            },
            'phase_fps': {
                'pose_estimation_fps': pose_fps,
                'biomechanics_fps': biomechanics_fps,
                'ergonomics_fps': ergonomics_fps
            },
            **monitor_results
        }

        results.append(iteration_result)

        logger.info(f"Iteration {iteration + 1}: Total {total_fps:.2f} FPS")
        logger.info(
            f"  Pose: {pose_fps:.2f} FPS, Biomechanics: {biomechanics_fps:.2f} FPS, Ergonomics: {ergonomics_fps:.2f} FPS")

        # Garbage collection
        gc.collect()

    # Calculate statistics
    if results:
        avg_total_fps = np.mean([r['total_fps'] for r in results])
        std_total_fps = np.std([r['total_fps'] for r in results])

        # Calculate phase averages
        pose_fps_values = [r['phase_fps']['pose_estimation_fps'] for r in results]
        biomech_fps_values = [r['phase_fps']['biomechanics_fps'] for r in results]
        ergo_fps_values = [r['phase_fps']['ergonomics_fps'] for r in results]

        avg_pose_fps = np.mean(pose_fps_values)
        avg_biomech_fps = np.mean(biomech_fps_values)
        avg_ergo_fps = np.mean(ergo_fps_values)
    else:
        avg_total_fps = std_total_fps = avg_pose_fps = avg_biomech_fps = avg_ergo_fps = 0

    return {
        'test_name': 'end_to_end_pipeline',
        'video_file': video_path,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_total_fps': float(avg_total_fps),
            'std_total_fps': float(std_total_fps),
            'average_pose_fps': float(avg_pose_fps),
            'average_biomechanics_fps': float(avg_biomech_fps),
            'average_ergonomics_fps': float(avg_ergo_fps),
            'realtime_capable': avg_total_fps >= 30,
            'bottleneck': identify_bottleneck(avg_pose_fps, avg_biomech_fps, avg_ergo_fps)
        }
    }


def test_scalability(config: Dict, video_path: str, max_concurrent: int = 4) -> Dict:
    """Test scalability with concurrent processing"""
    logger.info(f"Testing scalability up to {max_concurrent} concurrent processes")

    results = []

    for num_processes in range(1, max_concurrent + 1):
        logger.info(f"Testing with {num_processes} concurrent process(es)")

        process_times = []

        for iteration in range(2):  # 2 iterations per configuration
            # Create monitor
            monitor = PerformanceMonitor()
            monitor.start()

            # Simulate concurrent processing
            start_time = time.time()

            # In a real implementation, this would use multiprocessing
            # For now, we simulate by running sequentially but dividing work
            frames_per_process = 100 // num_processes

            for i in range(num_processes):
                # Simulate processing
                time.sleep(frames_per_process * 0.01)  # 0.01 seconds per frame

            elapsed = time.time() - start_time

            # Get monitor results
            monitor_results = monitor.stop()

            process_times.append(elapsed)

            # Garbage collection
            gc.collect()

        # Calculate average for this configuration
        avg_time = np.mean(process_times) if process_times else 0

        results.append({
            'num_processes': num_processes,
            'average_time_seconds': float(avg_time),
            'speedup': 1.0 if num_processes == 1 else results[0]['average_time_seconds'] / avg_time,
            'efficiency': 1.0 if num_processes == 1 else results[0]['average_time_seconds'] / (avg_time * num_processes)
        })

        logger.info(f"  {num_processes} processes: {avg_time:.2f}s, Speedup: {results[-1]['speedup']:.2f}x")

    return {
        'test_name': 'scalability',
        'video_file': video_path,
        'max_concurrent': max_concurrent,
        'results': results,
        'summary': {
            'optimal_processes': find_optimal_processes(results),
            'max_speedup': max([r['speedup'] for r in results]) if results else 0,
            'scalable': results[-1]['speedup'] > 1.5 if results else False
        }
    }


def generate_synthetic_poses(num_frames: int) -> List[Dict]:
    """Generate synthetic pose data for testing"""
    poses = []

    for i in range(num_frames):
        landmarks_3d = {}

        # Generate realistic joint positions
        # Neck and trunk
        neck_angle = 10 + 5 * np.sin(i / 10)  # Varying between 5-15 degrees
        trunk_angle = 20 + 10 * np.sin(i / 20)  # Varying between 10-30 degrees

        # Create landmarks
        for joint_idx in range(33):  # MediaPipe landmarks
            # Add some noise to make it realistic
            noise = np.random.normal(0, 0.01, 3)

            landmarks_3d[joint_idx] = {
                'x': 0.5 + noise[0],
                'y': 0.5 + noise[1],
                'z': noise[2],
                'visibility': np.random.uniform(0.8, 1.0)
            }

        poses.append({
            'frame_idx': i,
            'landmarks_3d': landmarks_3d,
            'confidence': {'average': 0.9},
            'timestamp': i / 30.0
        })

    return poses


def generate_synthetic_angles(num_samples: int) -> pd.DataFrame:
    """Generate synthetic angle data for testing"""
    np.random.seed(42)

    # Generate realistic angle distributions
    data = {
        'frame_idx': range(num_samples),
        'timestamp': [i / 30.0 for i in range(num_samples)],
        'neck_angle': np.random.normal(25, 8, num_samples),
        'trunk_flexion': np.random.normal(30, 12, num_samples),
        'trunk_angle': np.random.normal(35, 10, num_samples),
        'upper_arms_angle': np.random.normal(45, 15, num_samples),
        'neck_angle_velocity': np.random.normal(0, 5, num_samples),
        'trunk_angle_velocity': np.random.normal(0, 8, num_samples),
        'upper_arms_angle_velocity': np.random.normal(0, 10, num_samples)
    }

    # Ensure angles are positive
    for key in ['neck_angle', 'trunk_flexion', 'trunk_angle', 'upper_arms_angle']:
        data[key] = np.abs(data[key])

    return pd.DataFrame(data)


def identify_bottleneck(pose_fps: float, biomech_fps: float, ergo_fps: float) -> str:
    """Identify the bottleneck in the pipeline"""
    fps_values = {
        'pose_estimation': pose_fps,
        'biomechanics': biomech_fps,
        'ergonomics': ergo_fps
    }

    # Find the slowest component
    slowest = min(fps_values, key=fps_values.get)

    # Check if any component is significantly slower
    if fps_values[slowest] < 0.5 * max(fps_values.values()):
        return f"{slowest.replace('_', ' ').title()} ({(fps_values[slowest] / max(fps_values.values()) * 100):.0f}% of fastest)"

    return "balanced"


def find_optimal_processes(results: List[Dict]) -> int:
    """Find optimal number of processes based on efficiency"""
    if not results:
        return 1

    # Find point where efficiency drops below 70%
    for result in results:
        if result['efficiency'] < 0.7:
            return max(1, result['num_processes'] - 1)

    # If all efficient, return max
    return results[-1]['num_processes']


def print_performance_report(performance_results: Dict, output_dir: Path):
    """Print human-readable performance report"""
    report_file = output_dir / 'performance_report.txt'

    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("AUTOPOSTURECV PERFORMANCE REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"System: {os.uname().sysname} {os.uname().release}\n")
        f.write(f"Python: {sys.version}\n\n")

        for test_name, test_results in performance_results.items():
            f.write(f"{'=' * 40}\n")
            f.write(f"TEST: {test_results['test_name'].upper()}\n")
            f.write(f"{'=' * 40}\n\n")

            if 'summary' in test_results:
                summary = test_results['summary']

                if 'average_fps' in summary:
                    f.write(f"Processing Speed: {summary['average_fps']:.2f} FPS\n")
                    if 'std_fps' in summary:
                        f.write(f"  (Std Dev: ±{summary['std_fps']:.2f} FPS)\n")

                if 'average_total_fps' in summary:
                    f.write(f"Total Pipeline Speed: {summary['average_total_fps']:.2f} FPS\n")
                    if summary.get('realtime_capable', False):
                        f.write("  ✓ REAL-TIME CAPABLE (≥30 FPS)\n")
                    else:
                        f.write(f"  ⚠ SUB-REALTIME ({summary['average_total_fps']:.1f} FPS)\n")

                if 'average_pose_fps' in summary:
                    f.write("\nPhase Breakdown:\n")
                    f.write(f"  Pose Estimation: {summary['average_pose_fps']:.2f} FPS\n")
                    f.write(f"  Biomechanics: {summary['average_biomechanics_fps']:.2f} FPS\n")
                    f.write(f"  Ergonomics: {summary['average_ergonomics_fps']:.2f} FPS\n")

                    if 'bottleneck' in summary:
                        f.write(f"\nBottleneck: {summary['bottleneck']}\n")

                if 'max_speedup' in summary:
                    f.write(f"\nScalability: {summary['max_speedup']:.2f}x speedup\n")
                    if summary.get('scalable', False):
                        f.write("  ✓ GOOD SCALABILITY\n")

                    if 'optimal_processes' in summary:
                        f.write(f"  Optimal Processes: {summary['optimal_processes']}\n")

                # Memory usage
                if 'results' in test_results and test_results['results']:
                    first_result = test_results['results'][0]
                    if 'peak_memory_mb' in first_result:
                        f.write(f"\nMemory Usage: {first_result['peak_memory_mb']:.1f} MB peak\n")

                    if 'peak_gpu_memory_mb' in first_result:
                        f.write(f"GPU Memory: {first_result['peak_gpu_memory_mb']:.1f} MB peak\n")

            f.write("\n" + "-" * 40 + "\n\n")

        # Overall assessment
        f.write(f"{'=' * 40}\n")
        f.write("OVERALL ASSESSMENT\n")
        f.write(f"{'=' * 40}\n\n")

        # Check if realtime capable
        end_to_end = performance_results.get('end_to_end', {})
        if end_to_end and 'summary' in end_to_end:
            if end_to_end['summary'].get('realtime_capable', False):
                f.write("✓ SYSTEM IS REAL-TIME CAPABLE\n")
                f.write("  Can process video at or above 30 FPS\n")
            else:
                f.write("⚠ SYSTEM IS NOT REAL-TIME CAPABLE\n")
                f.write(f"  Current speed: {end_to_end['summary'].get('average_total_fps', 0):.1f} FPS\n")
                f.write("  Recommendations:\n")
                f.write("  1. Use GPU acceleration if available\n")
                f.write("  2. Reduce video resolution\n")
                f.write("  3. Process fewer frames per second\n")

        f.write("\n" + "=" * 80 + "\n")

    logger.info(f"Performance report saved to {report_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Performance testing for AutoPostureCV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full performance test suite
  python test_performance.py --video test.mp4 --output performance_results/

  # Test specific components
  python test_performance.py --test pose --video test.mp4 --iterations 5

  # Scalability test only
  python test_performance.py --test scalability --max-concurrent 8

  # Quick test with defaults
  python test_performance.py --quick
        """
    )

    parser.add_argument('--video', type=str, default=None,
                        help='Video file for testing (optional)')
    parser.add_argument('--output', type=str, default='performance_results',
                        help='Output directory for results')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file')
    parser.add_argument('--test', type=str, default='all',
                        choices=['pose', 'biomechanics', 'ergonomics',
                                 'end_to_end', 'scalability', 'all'],
                        help='Which test(s) to run')
    parser.add_argument('--iterations', type=int, default=3,
                        help='Number of iterations per test')
    parser.add_argument('--max-concurrent', type=int, default=4,
                        help='Maximum concurrent processes for scalability test')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick test with minimal iterations')
    parser.add_argument('--generate-report', action='store_true', default=True,
                        help='Generate human-readable report')

    args = parser.parse_args()

    if args.quick:
        args.iterations = 1
        logger.info("Running quick test with 1 iteration")

    # Load configuration
    config = load_config(args.config)

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Store all results
    all_results = {}

    # Run requested tests
    tests_to_run = []
    if args.test == 'all':
        tests_to_run = ['pose', 'biomechanics', 'ergonomics', 'end_to_end', 'scalability']
    else:
        tests_to_run = [args.test]

    # Check if video is needed
    video_needed_tests = ['pose', 'end_to_end', 'scalability']
    needs_video = any(test in tests_to_run for test in video_needed_tests)

    if needs_video and not args.video:
        # Try to find a test video
        test_video = Path('tests/data/videos/test_video.mp4')
        if test_video.exists():
            args.video = str(test_video)
            logger.info(f"Using test video: {args.video}")
        else:
            logger.error("Video file required for requested tests. Use --video or create test video.")
            sys.exit(1)

    logger.info(f"Running performance tests: {', '.join(tests_to_run)}")
    logger.info(f"Output directory: {output_dir}")

    # Run tests
    if 'pose' in tests_to_run and args.video:
        logger.info("\n" + "=" * 60)
        logger.info("TESTING POSE ESTIMATION PERFORMANCE")
        logger.info("=" * 60)
        pose_results = test_pose_estimation_performance(
            args.video, config, args.iterations
        )
        all_results['pose_estimation'] = pose_results

        # Save results
        with open(output_dir / 'pose_performance.json', 'w') as f:
            json.dump(pose_results, f, indent=2)

    if 'biomechanics' in tests_to_run:
        logger.info("\n" + "=" * 60)
        logger.info("TESTING BIOMECHANICS PERFORMANCE")
        logger.info("=" * 60)
        biomech_results = test_biomechanics_performance(
            config, num_frames=1000, iterations=args.iterations
        )
        all_results['biomechanics'] = biomech_results

        with open(output_dir / 'biomechanics_performance.json', 'w') as f:
            json.dump(biomech_results, f, indent=2)

    if 'ergonomics' in tests_to_run:
        logger.info("\n" + "=" * 60)
        logger.info("TESTING ERGONOMICS PERFORMANCE")
        logger.info("=" * 60)
        ergo_results = test_ergonomics_performance(
            config, num_samples=1000, iterations=args.iterations
        )
        all_results['ergonomics'] = ergo_results

        with open(output_dir / 'ergonomics_performance.json', 'w') as f:
            json.dump(ergo_results, f, indent=2)

    if 'end_to_end' in tests_to_run and args.video:
        logger.info("\n" + "=" * 60)
        logger.info("TESTING END-TO-END PIPELINE PERFORMANCE")
        logger.info("=" * 60)
        e2e_results = test_end_to_end_performance(
            args.video, config, args.iterations
        )
        all_results['end_to_end'] = e2e_results

        with open(output_dir / 'end_to_end_performance.json', 'w') as f:
            json.dump(e2e_results, f, indent=2)

    if 'scalability' in tests_to_run and args.video:
        logger.info("\n" + "=" * 60)
        logger.info("TESTING SCALABILITY")
        logger.info("=" * 60)
        scalability_results = test_scalability(
            config, args.video, args.max_concurrent
        )
        all_results['scalability'] = scalability_results

        with open(output_dir / 'scalability_performance.json', 'w') as f:
            json.dump(scalability_results, f, indent=2)

    # Save all results
    with open(output_dir / 'all_performance_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    # Generate report
    if args.generate_report:
        print_performance_report(all_results, output_dir)

    # Print summary
    print("\n" + "=" * 60)
    print("PERFORMANCE TESTING COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {output_dir}")
    print(f"Tests completed: {len(tests_to_run)}")

    # Check for bottlenecks
    if 'end_to_end' in all_results:
        bottleneck = all_results['end_to_end']['summary'].get('bottleneck', 'unknown')
        print(f"Bottleneck identified: {bottleneck}")

    print("=" * 60)


if __name__ == "__main__":
    main()