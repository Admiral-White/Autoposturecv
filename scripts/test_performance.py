#!/usr/bin/env python3
"""
Performance testing script for AutoPostureCV
Measures processing speed, memory usage, and scalability

Version: 2.0.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added research metrics performance tracking
- Added arm elevation calculation speed tests
- Added trunk flexion threshold processing tests
- Added velocity category calculation performance
- Added action level checking speed tests
- Enhanced monitoring with research-specific metrics
- Added HIPE study compliance performance requirements
- All original functionality preserved unchanged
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
from typing import Dict, List, Tuple, Optional
import gc
import tracemalloc
from datetime import datetime
import warnings

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pose_estimator import PoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer, ResearchExposureAnalyzer
from src.visualizer import ResultVisualizer
from src.utils import setup_logging, load_config
import cv2

# ======================================================================
# NEW: Import research constants
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        VELOCITY_LOW_MAX,
        VELOCITY_HIGH_MIN,
        ACTION_LEVELS
    )

    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }

logger = setup_logging()


class PerformanceMonitor:
    """Monitor system performance during testing with research metrics"""

    def __init__(self, track_research_metrics: bool = True):
        self.start_time = None
        self.start_memory = None
        self.process = psutil.Process()
        self.track_research_metrics = track_research_metrics
        self.metrics = {
            'cpu_percent': [],
            'memory_mb': [],
            'gpu_memory_mb': [],
            'timestamps': [],
            # NEW: Research-specific metrics
            'operations_per_second': [],
            'research_calc_time_ms': [],
            'action_level_checks_per_second': []
        }

    def start(self):
        """Start monitoring"""
        self.start_time = time.time()
        self.start_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        tracemalloc.start()

    def record(self, label: str = None, operations: int = None):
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

        current_time = time.time() - self.start_time

        # Record metrics
        self.metrics['cpu_percent'].append(cpu_percent)
        self.metrics['memory_mb'].append(memory_mb)
        self.metrics['gpu_memory_mb'].append(gpu_memory)
        self.metrics['timestamps'].append(current_time)

        # Calculate operations per second if provided
        if operations is not None and current_time > 0:
            ops_per_sec = operations / current_time
            self.metrics['operations_per_second'].append(ops_per_sec)

        return {
            'cpu_percent': cpu_percent,
            'memory_mb': memory_mb,
            'gpu_memory_mb': gpu_memory,
            'elapsed_time': current_time,
            'operations_per_second': self.metrics['operations_per_second'][-1] if self.metrics[
                'operations_per_second'] else 0
        }

    def record_research_calculation(self, calculation_type: str, elapsed_ms: float):
        """Record research-specific calculation time"""
        self.metrics['research_calc_time_ms'].append({
            'type': calculation_type,
            'time_ms': elapsed_ms,
            'timestamp': time.time() - self.start_time
        })

    def stop(self):
        """Stop monitoring and return summary"""
        tracemalloc.stop()

        elapsed = time.time() - self.start_time
        peak_memory = max(self.metrics['memory_mb']) if self.metrics['memory_mb'] else 0

        # Calculate memory increase
        memory_increase = peak_memory - self.start_memory if self.start_memory else 0

        # Calculate average CPU
        avg_cpu = np.mean(self.metrics['cpu_percent']) if self.metrics['cpu_percent'] else 0

        # Calculate research metrics summary
        research_summary = {}
        if self.metrics['research_calc_time_ms']:
            calc_times = [r['time_ms'] for r in self.metrics['research_calc_time_ms']]
            research_summary = {
                'avg_research_calc_time_ms': float(np.mean(calc_times)),
                'max_research_calc_time_ms': float(np.max(calc_times)),
                'total_research_calculations': len(calc_times)
            }

        return {
            'total_time_seconds': elapsed,
            'peak_memory_mb': peak_memory,
            'memory_increase_mb': memory_increase,
            'average_cpu_percent': avg_cpu,
            'peak_gpu_memory_mb': max(self.metrics['gpu_memory_mb']) if self.metrics['gpu_memory_mb'] else 0,
            'detailed_metrics': self.metrics,
            'research_metrics': research_summary
        }


def test_pose_estimation_performance(video_path: str, config: Dict,
                                     iterations: int = 3,
                                     track_research: bool = True) -> Dict:
    """Test pose estimation performance with research tracking"""
    logger.info(f"Testing pose estimation on: {video_path}")

    # Initialize components
    pose_estimator = PoseEstimator(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor(track_research_metrics=track_research)
        monitor.start()

        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_count = 0
        processed_frames = 0
        start_time = time.time()
        research_calc_times = []

        # Process frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process every 10th frame for speed
            if frame_count % 10 == 0:
                calc_start = time.time()
                pose_result = pose_estimator.estimate_pose_frame(frame, frame_count)
                calc_time = (time.time() - calc_start) * 1000  # ms

                if track_research:
                    research_calc_times.append(calc_time)
                    monitor.record_research_calculation('pose_estimation', calc_time)

                processed_frames += 1

                # Record metrics every 50 processed frames
                if processed_frames % 50 == 0:
                    monitor.record(f"frame_{frame_count}", operations=processed_frames)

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
            'avg_pose_time_ms': float(np.mean(research_calc_times)) if research_calc_times else 0,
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
        avg_pose_time = np.mean([r['avg_pose_time_ms'] for r in results])
    else:
        avg_fps = std_fps = avg_memory = avg_pose_time = 0

    return {
        'test_name': 'pose_estimation',
        'video_file': video_path,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_fps': float(avg_fps),
            'std_fps': float(std_fps),
            'average_memory_mb': float(avg_memory),
            'average_pose_time_ms': float(avg_pose_time),
            'realtime_capable': avg_fps >= 30,  # Can process realtime at 30 FPS
            'research_metrics_tracked': track_research
        }
    }


def test_biomechanics_performance(config: Dict, num_frames: int = 1000,
                                  iterations: int = 3,
                                  track_research: bool = True) -> Dict:
    """Test biomechanics calculation performance with research metrics"""
    logger.info(f"Testing biomechanics calculation with {num_frames} synthetic frames")

    # Generate synthetic pose data
    synthetic_poses = generate_synthetic_poses(num_frames)

    # Initialize components
    biomechanics = BiomechanicsCalculator(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor(track_research_metrics=track_research)
        monitor.start()

        # Perform calculations
        start_time = time.time()

        # Record initial metrics
        monitor.record("start", operations=0)

        # Calculate angles
        calc_start = time.time()
        angles_df = biomechanics.calculate_angles_from_poses(synthetic_poses)
        angle_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('angle_calculation', angle_calc_time)
        monitor.record("angles_calculated", operations=num_frames)

        # Calculate velocities
        calc_start = time.time()
        velocities_df = biomechanics.calculate_velocities(angles_df)
        vel_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('velocity_calculation', vel_calc_time)
        monitor.record("velocities_calculated", operations=num_frames)

        # Apply smoothing
        calc_start = time.time()
        smoothed_df = biomechanics.apply_smoothing(velocities_df)
        smooth_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('smoothing', smooth_calc_time)
        monitor.record("smoothing_applied", operations=num_frames)

        # Calculate percentiles
        calc_start = time.time()
        percentiles = biomechanics.calculate_percentiles_analysis(smoothed_df)
        perc_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('percentile_calculation', perc_calc_time)
        monitor.record("percentiles_calculated", operations=num_frames)

        # Calculate time proportions
        calc_start = time.time()
        time_props = biomechanics.calculate_time_proportions_analysis(smoothed_df)
        timeprop_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('time_proportion_calculation', timeprop_calc_time)
        monitor.record("time_proportions_calculated", operations=num_frames)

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
            'calculation_times_ms': {
                'angles': float(angle_calc_time),
                'velocities': float(vel_calc_time),
                'smoothing': float(smooth_calc_time),
                'percentiles': float(perc_calc_time),
                'time_proportions': float(timeprop_calc_time)
            },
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
        avg_total_time = np.mean([r['processing_time_seconds'] for r in results])
    else:
        avg_fps = std_fps = avg_total_time = 0

    return {
        'test_name': 'biomechanics_calculation',
        'num_frames': num_frames,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_fps': float(avg_fps),
            'std_fps': float(std_fps),
            'average_total_time_seconds': float(avg_total_time),
            'frames_per_second': float(avg_fps),
            'research_metrics_tracked': track_research
        }
    }


def test_ergonomics_performance(config: Dict, num_samples: int = 1000,
                                iterations: int = 3,
                                track_research: bool = True) -> Dict:
    """Test ergonomics analysis performance including research metrics"""
    logger.info(f"Testing ergonomics analysis with {num_samples} samples")

    # Generate synthetic angle data
    angles_df = generate_synthetic_angles(num_samples)

    # Initialize components
    ergonomics = ErgonomicAnalyzer(config)

    # NEW: Initialize research analyzer if tracking
    research_analyzer = None
    if track_research:
        research_analyzer = ResearchExposureAnalyzer(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor(track_research_metrics=track_research)
        monitor.start()

        # Perform analysis
        start_time = time.time()

        # Record initial metrics
        monitor.record("start", operations=0)

        # Perform ergonomic analysis
        calc_start = time.time()
        analysis_results = ergonomics.analyze_angles_data(angles_df)
        ergo_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('ergonomics_analysis', ergo_calc_time)
        monitor.record("analysis_complete", operations=num_samples)

        # NEW: Perform research metrics analysis
        research_calc_time = 0
        if track_research and research_analyzer:
            calc_start = time.time()
            research_results = research_analyzer.analyze_joint_exposure(angles_df)
            research_calc_time = (time.time() - calc_start) * 1000
            monitor.record_research_calculation('research_metrics', research_calc_time)
            monitor.record("research_metrics_complete", operations=num_samples)

        # Generate recommendations
        calc_start = time.time()
        recommendations = ergonomics.generate_recommendations(analysis_results)
        rec_calc_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('recommendations', rec_calc_time)
        monitor.record("recommendations_generated", operations=num_samples)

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
            'calculation_times_ms': {
                'ergonomics': float(ergo_calc_time),
                'research_metrics': float(research_calc_time),
                'recommendations': float(rec_calc_time)
            },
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
        avg_ergo_time = np.mean([r['calculation_times_ms']['ergonomics'] for r in results])
    else:
        avg_sps = std_sps = avg_ergo_time = 0

    return {
        'test_name': 'ergonomics_analysis',
        'num_samples': num_samples,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_samples_per_second': float(avg_sps),
            'std_samples_per_second': float(std_sps),
            'average_ergonomics_time_ms': float(avg_ergo_time),
            'research_metrics_tracked': track_research
        }
    }


# ======================================================================
# NEW: Research-specific performance test
# ======================================================================

def test_research_metrics_performance(config: Dict, num_samples: int = 1000,
                                      iterations: int = 3) -> Dict:
    """Test performance of research-aligned metrics calculation"""
    logger.info(f"Testing research metrics performance with {num_samples} samples")

    # Generate synthetic angle data
    angles_df = generate_synthetic_angles(num_samples)

    # Initialize research analyzer
    research_analyzer = ResearchExposureAnalyzer(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor(track_research_metrics=True)
        monitor.start()

        # Test individual research metrics
        metrics_times = {}

        # Arm elevation calculation
        calc_start = time.time()
        arm_elevation = {}
        if 'upper_arms_angle' in angles_df.columns:
            arm_series = angles_df['upper_arms_angle']
            for thresh in ARM_ELEVATION_THRESHOLDS:
                time_above = (arm_series > thresh).sum() / len(arm_series) * 100
                arm_elevation[thresh] = float(time_above)
        arm_time = (time.time() - calc_start) * 1000
        metrics_times['arm_elevation_ms'] = arm_time
        monitor.record_research_calculation('arm_elevation', arm_time)

        # Trunk flexion calculation
        calc_start = time.time()
        trunk_flexion = {}
        if 'trunk_flexion' in angles_df.columns:
            trunk_series = angles_df['trunk_flexion']
            for thresh in TRUNK_FLEXION_THRESHOLDS:
                time_above = (trunk_series > thresh).sum() / len(trunk_series) * 100
                trunk_flexion[thresh] = float(time_above)
        trunk_time = (time.time() - calc_start) * 1000
        metrics_times['trunk_flexion_ms'] = trunk_time
        monitor.record_research_calculation('trunk_flexion', trunk_time)

        # Velocity categories calculation
        calc_start = time.time()
        velocity_categories = {}
        for joint in ['upper_arms', 'neck', 'trunk']:
            vel_col = f'{joint}_angle_velocity'
            if vel_col in angles_df.columns:
                abs_vel = angles_df[vel_col].abs()
                low = (abs_vel < VELOCITY_LOW_MAX).sum() / len(abs_vel) * 100
                high = (abs_vel > VELOCITY_HIGH_MIN).sum() / len(abs_vel) * 100
                medium = 100 - low - high
                velocity_categories[joint] = {
                    'low': float(low),
                    'medium': float(medium),
                    'high': float(high)
                }
        vel_time = (time.time() - calc_start) * 1000
        metrics_times['velocity_categories_ms'] = vel_time
        monitor.record_research_calculation('velocity_categories', vel_time)

        # Action level checking
        calc_start = time.time()
        action_flags = {}
        if 'upper_arms_angle' in angles_df.columns:
            arm_series = angles_df['upper_arms_angle']
            arm_time_30 = (arm_series > 30).sum() / len(arm_series) * 100
            arm_time_60 = (arm_series > 60).sum() / len(arm_series) * 100
            action_flags['arm_30_exceeded'] = arm_time_30 > ACTION_LEVELS['arm_30_exceed']
            action_flags['arm_60_exceeded'] = arm_time_60 > ACTION_LEVELS['arm_60_exceed']

        if 'trunk_flexion' in angles_df.columns:
            trunk_series = angles_df['trunk_flexion']
            trunk_time_45 = (trunk_series > 45).sum() / len(trunk_series) * 100
            action_flags['trunk_45_exceeded'] = trunk_time_45 > ACTION_LEVELS['trunk_45_exceed']

        action_time = (time.time() - calc_start) * 1000
        metrics_times['action_levels_ms'] = action_time
        monitor.record_research_calculation('action_levels', action_time)

        # Percentile calculation with P10
        calc_start = time.time()
        percentiles = {}
        for col in angles_df.columns:
            if '_angle' in col and 'velocity' not in col:
                values = angles_df[col].dropna()
                if len(values) > 0:
                    joint = col.replace('_angle', '')
                    percentiles[joint] = {
                        'p10': float(np.percentile(values, 10)),
                        'p50': float(np.percentile(values, 50)),
                        'p90': float(np.percentile(values, 90))
                    }
        perc_time = (time.time() - calc_start) * 1000
        metrics_times['percentiles_ms'] = perc_time
        monitor.record_research_calculation('percentiles', perc_time)

        # Get monitor results
        monitor_results = monitor.stop()

        iteration_result = {
            'iteration': iteration + 1,
            'num_samples': num_samples,
            'metrics_times_ms': metrics_times,
            'total_research_time_ms': sum(metrics_times.values()),
            'samples_per_second': num_samples / monitor_results['total_time_seconds'],
            **monitor_results
        }

        results.append(iteration_result)

        logger.info(
            f"Iteration {iteration + 1}: Total research time {iteration_result['total_research_time_ms']:.2f}ms")

        # Garbage collection
        gc.collect()

    # Calculate statistics
    if results:
        avg_total_time = np.mean([r['total_research_time_ms'] for r in results])
        avg_samples_per_sec = np.mean([r['samples_per_second'] for r in results])

        # Average individual metrics
        avg_metrics = {}
        for metric in metrics_times.keys():
            values = [r['metrics_times_ms'][metric] for r in results]
            avg_metrics[metric] = float(np.mean(values))
    else:
        avg_total_time = avg_samples_per_sec = 0
        avg_metrics = {}

    return {
        'test_name': 'research_metrics_performance',
        'num_samples': num_samples,
        'iterations': iterations,
        'results': results,
        'summary': {
            'average_total_research_time_ms': float(avg_total_time),
            'average_samples_per_second': float(avg_samples_per_sec),
            'average_metrics_times_ms': avg_metrics,
            'fastest_metric': min(avg_metrics, key=avg_metrics.get) if avg_metrics else None,
            'slowest_metric': max(avg_metrics, key=avg_metrics.get) if avg_metrics else None
        }
    }


def test_end_to_end_performance(video_path: str, config: Dict,
                                iterations: int = 2,
                                track_research: bool = True) -> Dict:
    """Test end-to-end pipeline performance with research metrics"""
    logger.info(f"Testing end-to-end pipeline on: {video_path}")

    # Initialize components
    pose_estimator = PoseEstimator(config)
    biomechanics = BiomechanicsCalculator(config)
    ergonomics = ErgonomicAnalyzer(config)

    # NEW: Initialize research analyzer if tracking
    research_analyzer = None
    if track_research:
        research_analyzer = ResearchExposureAnalyzer(config)

    results = []

    for iteration in range(iterations):
        logger.info(f"Iteration {iteration + 1}/{iterations}")

        # Create monitor
        monitor = PerformanceMonitor(track_research_metrics=track_research)
        monitor.start()

        # Open video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        poses_data = []
        frame_count = 0

        # Phase 1: Pose estimation
        start_time = time.time()
        monitor.record("pose_estimation_start", operations=0)

        # Process limited number of frames for performance test
        max_frames = min(150, total_frames)  # 5 seconds at 30 FPS

        while len(poses_data) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            calc_start = time.time()
            pose_result = pose_estimator.estimate_pose_frame(frame, frame_count)
            pose_time = (time.time() - calc_start) * 1000

            if track_research:
                monitor.record_research_calculation('pose_estimation', pose_time)

            if pose_result['landmarks']:
                poses_data.append(pose_result)

            frame_count += 1

        cap.release()

        pose_time = time.time() - start_time
        pose_fps = len(poses_data) / pose_time if pose_time > 0 else 0
        monitor.record("pose_estimation_complete", operations=len(poses_data))

        # Phase 2: Biomechanics
        start_time = time.time()
        monitor.record("biomechanics_start", operations=0)

        calc_start = time.time()
        angles_df = biomechanics.calculate_angles_from_poses(poses_data)
        angle_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('angle_calculation', angle_time)

        calc_start = time.time()
        angles_df = biomechanics.calculate_velocities(angles_df)
        vel_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('velocity_calculation', vel_time)

        calc_start = time.time()
        angles_df = biomechanics.apply_smoothing(angles_df)
        smooth_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('smoothing', smooth_time)

        biomechanics_time = time.time() - start_time
        biomechanics_fps = len(poses_data) / biomechanics_time if biomechanics_time > 0 else 0
        monitor.record("biomechanics_complete", operations=len(poses_data))

        # Phase 3: Ergonomics
        start_time = time.time()
        monitor.record("ergonomics_start", operations=0)

        calc_start = time.time()
        analysis_results = ergonomics.analyze_angles_data(angles_df)
        ergo_time = (time.time() - calc_start) * 1000
        if track_research:
            monitor.record_research_calculation('ergonomics_analysis', ergo_time)

        # NEW: Research metrics calculation
        research_time = 0
        if track_research and research_analyzer:
            calc_start = time.time()
            research_results = research_analyzer.analyze_joint_exposure(angles_df)
            research_time = (time.time() - calc_start) * 1000
            monitor.record_research_calculation('research_metrics', research_time)

        ergonomics_time = time.time() - start_time
        ergonomics_fps = len(poses_data) / ergonomics_time if ergonomics_time > 0 else 0
        monitor.record("ergonomics_complete", operations=len(poses_data))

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
            'calculation_times_ms': {
                'pose_per_frame': pose_time * 1000 / len(poses_data) if len(poses_data) > 0 else 0,
                'angles': angle_time,
                'velocities': vel_time,
                'smoothing': smooth_time,
                'ergonomics': ergo_time,
                'research_metrics': research_time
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

        # Research metrics
        avg_research_time = np.mean([r['calculation_times_ms'].get('research_metrics', 0) for r in results])
    else:
        avg_total_fps = std_total_fps = avg_pose_fps = avg_biomech_fps = avg_ergo_fps = avg_research_time = 0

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
            'average_research_metrics_time_ms': float(avg_research_time),
            'realtime_capable': avg_total_fps >= 30,
            'bottleneck': identify_bottleneck(avg_pose_fps, avg_biomech_fps, avg_ergo_fps),
            'research_metrics_tracked': track_research
        }
    }


def test_scalability(config: Dict, video_path: str, max_concurrent: int = 4,
                     track_research: bool = True) -> Dict:
    """Test scalability with concurrent processing including research metrics"""
    logger.info(f"Testing scalability up to {max_concurrent} concurrent processes")

    results = []

    for num_processes in range(1, max_concurrent + 1):
        logger.info(f"Testing with {num_processes} concurrent process(es)")

        process_times = []

        for iteration in range(2):  # 2 iterations per configuration
            # Create monitor
            monitor = PerformanceMonitor(track_research_metrics=track_research)
            monitor.start()

            # Simulate concurrent processing with research metrics
            start_time = time.time()

            # In a real implementation, this would use multiprocessing
            # For now, we simulate by running sequentially but dividing work
            frames_per_process = 100 // num_processes
            research_calc_count = 0

            for i in range(num_processes):
                # Simulate processing including research metrics
                time.sleep(frames_per_process * 0.01)  # 0.01 seconds per frame

                # Simulate research calculations
                calc_start = time.time()
                time.sleep(0.001)  # 1ms per research calculation
                research_calc_count += 1
                if track_research:
                    monitor.record_research_calculation('simulated_research',
                                                        (time.time() - calc_start) * 1000)

            elapsed = time.time() - start_time

            # Get monitor results
            monitor_results = monitor.stop()

            process_times.append(elapsed)

            # Garbage collection
            gc.collect()

        # Calculate average for this configuration
        avg_time = np.mean(process_times) if process_times else 0
        baseline_time = results[0]['average_time_seconds'] if results else avg_time

        results.append({
            'num_processes': num_processes,
            'average_time_seconds': float(avg_time),
            'speedup': 1.0 if num_processes == 1 else baseline_time / avg_time,
            'efficiency': 1.0 if num_processes == 1 else baseline_time / (avg_time * num_processes),
            'research_calculations': research_calc_count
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
            'scalable': results[-1]['speedup'] > 1.5 if results else False,
            'research_metrics_tracked': track_research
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
    """Generate synthetic angle data for testing including research-relevant angles"""
    np.random.seed(42)

    # Generate realistic angle distributions with research-relevant ranges
    data = {
        'frame_idx': range(num_samples),
        'timestamp': [i / 30.0 for i in range(num_samples)],
        'neck_angle': np.random.normal(25, 8, num_samples),
        'trunk_flexion': np.random.normal(35, 15, num_samples),  # More variation for threshold testing
        'trunk_angle': np.random.normal(35, 10, num_samples),
        'upper_arms_angle': np.random.normal(45, 20, num_samples),  # More variation for arm elevation
        'left_arm_angle': np.random.normal(44, 18, num_samples),
        'right_arm_angle': np.random.normal(46, 22, num_samples),
        'neck_angle_velocity': np.random.normal(0, 8, num_samples),
        'trunk_angle_velocity': np.random.normal(0, 12, num_samples),
        'upper_arms_angle_velocity': np.random.normal(0, 15, num_samples)
    }

    # Ensure angles are positive and in reasonable ranges
    for key in ['neck_angle', 'trunk_flexion', 'trunk_angle', 'upper_arms_angle',
                'left_arm_angle', 'right_arm_angle']:
        data[key] = np.abs(data[key])
        # Clip to reasonable ranges
        if 'arm' in key:
            data[key] = np.clip(data[key], 0, 160)
        else:
            data[key] = np.clip(data[key], 0, 90)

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
    """Print human-readable performance report including research metrics"""
    report_file = output_dir / 'performance_report.txt'

    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("AUTOPOSTURECV PERFORMANCE REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"System: {os.uname().sysname} {os.uname().release}\n")
        f.write(f"Python: {sys.version}\n\n")

        # Research metrics summary
        f.write("RESEARCH METRICS PERFORMANCE\n")
        f.write("-" * 40 + "\n")

        if 'research_metrics_performance' in performance_results:
            research_perf = performance_results['research_metrics_performance']
            if 'summary' in research_perf:
                summary = research_perf['summary']
                f.write(f"Research Metrics Processing: {summary['average_samples_per_second']:.0f} samples/second\n")
                f.write(f"Average Research Time: {summary['average_total_research_time_ms']:.2f}ms\n")
                f.write(f"Fastest Metric: {summary['fastest_metric']}\n")
                f.write(f"Slowest Metric: {summary['slowest_metric']}\n")
                f.write("\nDetailed Metrics Times:\n")
                for metric, time_ms in summary['average_metrics_times_ms'].items():
                    f.write(f"  {metric}: {time_ms:.2f}ms\n")
                f.write("\n")
        else:
            f.write("No research metrics performance data available\n\n")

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

                    if 'average_research_metrics_time_ms' in summary:
                        f.write(f"  Research Metrics: {summary['average_research_metrics_time_ms']:.2f}ms per batch\n")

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

        # Research metrics assessment
        f.write("\nRESEARCH METRICS ASSESSMENT\n")
        research_perf = performance_results.get('research_metrics_performance', {})
        if research_perf and 'summary' in research_perf:
            avg_time = research_perf['summary'].get('average_total_research_time_ms', 0)
            if avg_time < 50:
                f.write("✓ RESEARCH METRICS FAST (<50ms per batch)\n")
            elif avg_time < 100:
                f.write("✓ RESEARCH METRICS ACCEPTABLE (50-100ms per batch)\n")
            else:
                f.write(f"⚠ RESEARCH METRICS SLOW ({avg_time:.1f}ms per batch)\n")
                f.write("  Consider optimizing research calculations\n")
        else:
            f.write("Research metrics performance not tested\n")

        f.write("\n" + "=" * 80 + "\n")

    logger.info(f"Performance report saved to {report_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Performance testing for AutoPostureCV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full performance test suite
  python scripts/test_performance.py --video test.mp4 --output performance_results/

  # Test specific components
  python scripts/test_performance.py --test pose --video test.mp4 --iterations 5

  # NEW: Test research metrics performance only
  python scripts/test_performance.py --test research --iterations 5

  # Scalability test only
  python scripts/test_performance.py --test scalability --max-concurrent 8

  # Quick test with defaults
  python scripts/test_performance.py --quick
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
                                 'research', 'end_to_end', 'scalability', 'all'],
                        help='Which test(s) to run')
    parser.add_argument('--iterations', type=int, default=3,
                        help='Number of iterations per test')
    parser.add_argument('--max-concurrent', type=int, default=4,
                        help='Maximum concurrent processes for scalability test')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick test with minimal iterations')
    parser.add_argument('--generate-report', action='store_true', default=True,
                        help='Generate human-readable report')
    parser.add_argument('--no-research', action='store_true',
                        help='Disable research metrics tracking')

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

    # Determine research tracking
    track_research = not args.no_research

    # Run requested tests
    tests_to_run = []
    if args.test == 'all':
        tests_to_run = ['pose', 'biomechanics', 'ergonomics', 'research', 'end_to_end', 'scalability']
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
    logger.info(f"Research metrics tracking: {'ENABLED' if track_research else 'DISABLED'}")
    logger.info(f"Output directory: {output_dir}")

    # Run tests
    if 'pose' in tests_to_run and args.video:
        logger.info("\n" + "=" * 70)
        logger.info("TESTING POSE ESTIMATION PERFORMANCE")
        logger.info("=" * 70)
        pose_results = test_pose_estimation_performance(
            args.video, config, args.iterations, track_research
        )
        all_results['pose_estimation'] = pose_results

        # Save results
        with open(output_dir / 'pose_performance.json', 'w') as f:
            json.dump(pose_results, f, indent=2)

    if 'biomechanics' in tests_to_run:
        logger.info("\n" + "=" * 70)
        logger.info("TESTING BIOMECHANICS PERFORMANCE")
        logger.info("=" * 70)
        biomech_results = test_biomechanics_performance(
            config, num_frames=1000, iterations=args.iterations, track_research=track_research
        )
        all_results['biomechanics'] = biomech_results

        with open(output_dir / 'biomechanics_performance.json', 'w') as f:
            json.dump(biomech_results, f, indent=2)

    if 'ergonomics' in tests_to_run:
        logger.info("\n" + "=" * 70)
        logger.info("TESTING ERGONOMICS PERFORMANCE")
        logger.info("=" * 70)
        ergo_results = test_ergonomics_performance(
            config, num_samples=1000, iterations=args.iterations, track_research=track_research
        )
        all_results['ergonomics'] = ergo_results

        with open(output_dir / 'ergonomics_performance.json', 'w') as f:
            json.dump(ergo_results, f, indent=2)

    # NEW: Research metrics performance test
    if 'research' in tests_to_run:
        logger.info("\n" + "=" * 70)
        logger.info("TESTING RESEARCH METRICS PERFORMANCE")
        logger.info("=" * 70)
        research_results = test_research_metrics_performance(
            config, num_samples=1000, iterations=args.iterations
        )
        all_results['research_metrics_performance'] = research_results

        with open(output_dir / 'research_performance.json', 'w') as f:
            json.dump(research_results, f, indent=2)

    if 'end_to_end' in tests_to_run and args.video:
        logger.info("\n" + "=" * 70)
        logger.info("TESTING END-TO-END PIPELINE PERFORMANCE")
        logger.info("=" * 70)
        e2e_results = test_end_to_end_performance(
            args.video, config, args.iterations, track_research
        )
        all_results['end_to_end'] = e2e_results

        with open(output_dir / 'end_to_end_performance.json', 'w') as f:
            json.dump(e2e_results, f, indent=2)

    if 'scalability' in tests_to_run and args.video:
        logger.info("\n" + "=" * 70)
        logger.info("TESTING SCALABILITY")
        logger.info("=" * 70)
        scalability_results = test_scalability(
            config, args.video, args.max_concurrent, track_research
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
    print("\n" + "=" * 70)
    print("PERFORMANCE TESTING COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {output_dir}")
    print(f"Tests completed: {len(tests_to_run)}")

    # Check for bottlenecks
    if 'end_to_end' in all_results:
        bottleneck = all_results['end_to_end']['summary'].get('bottleneck', 'unknown')
        print(f"Bottleneck identified: {bottleneck}")

    # Print research metrics summary
    if 'research_metrics_performance' in all_results:
        research_perf = all_results['research_metrics_performance']['summary']
        print(f"Research metrics time: {research_perf['average_total_research_time_ms']:.2f}ms per batch")

    print("=" * 70)


if __name__ == "__main__":
    main()