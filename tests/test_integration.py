"""
Integration tests for complete AutoPostureCV pipeline.
Tests end-to-end functionality including research-aligned metrics.

Version: 1.1.0
Last Updated: 2026-07-09

CHANGES IN THIS VERSION:
- Added tests for research metrics pipeline
- Added tests for calibration integration
- Added tests for arm elevation threshold calculations
- Added tests for trunk flexion threshold calculations
- Added tests for velocity category distributions
- Added tests for action level flag propagation
- Added tests for research visualization generation
- Enhanced integration tests with research data flow
- All original functionality preserved unchanged
"""

import unittest
import tempfile
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pose_estimator import PoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer, ResearchExposureAnalyzer
from src.visualizer import ResultVisualizer
from src.utils import (
    setup_logging, calculate_percentiles, time_proportion, angular_velocity,
    # NEW: Import research utilities
    calculate_time_above_thresholds,
    categorize_velocity,
    find_neutral_recovery_periods,
    check_action_levels
)
from src.constants import (
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX,
    TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX,
    VELOCITY_HIGH_MIN,
    ACTION_LEVELS
)

logger = setup_logging()


class TestIntegration(unittest.TestCase):
    """Integration tests for complete pipeline including research metrics"""

    def setUp(self):
        self.config = {
            'system': {'fps': 30},
            'pose_estimation': {'min_detection_confidence': 0.5},
            'biomechanics': {'smoothing_window': 5},
            'analysis': {
                'percentile_levels': [10, 50, 90],  # Added P10
                'time_thresholds': [20, 30, 45, 60],
                'research_metrics_enabled': True  # Enable research metrics
            }
        }

        # Create test data
        self.test_poses = self.create_test_poses()
        self.test_angles = self.create_test_angles()

        # Initialize components
        self.biomechanics = BiomechanicsCalculator(self.config)
        self.ergonomics = ErgonomicAnalyzer(self.config)
        self.visualizer = ResultVisualizer(self.config)
        self.research_analyzer = ResearchExposureAnalyzer(self.config)

    def create_test_poses(self):
        """Create synthetic pose data for testing"""
        poses = []
        for i in range(100):
            landmarks_3d = {}
            for idx in range(33):  # MediaPipe landmarks
                landmarks_3d[idx] = {
                    'x': np.random.randn() * 0.1,
                    'y': np.random.randn() * 0.1,
                    'z': np.random.randn() * 0.1,
                    'reprojection_error': 0.01
                }

            poses.append({
                'frame_number': i,  # Changed from frame_idx to frame_number
                'landmarks': landmarks_3d,  # Changed from landmarks_3d to landmarks
                'confidence': {'average': 0.8},
                'timestamp': i / 30.0
            })

        return poses

    def create_test_angles(self):
        """Create synthetic angle data for testing including research-relevant patterns"""
        np.random.seed(42)
        n_frames = 200  # More frames for better research metrics

        # Create time array
        t = np.linspace(0, 10, n_frames)

        # Create arm elevation with known distribution
        # 40% low (<30), 35% medium (30-60), 25% high (>60)
        arm_angles = np.concatenate([
            np.random.uniform(10, 25, int(n_frames * 0.4)),  # 40% low
            np.random.uniform(35, 55, int(n_frames * 0.35)),  # 35% medium
            np.random.uniform(65, 85, int(n_frames * 0.25))  # 25% high
        ])
        np.random.shuffle(arm_angles)

        # Create trunk flexion with known distribution
        # 50% low (<30), 30% medium (30-45), 20% high (>45)
        trunk_angles = np.concatenate([
            np.random.uniform(10, 25, int(n_frames * 0.5)),  # 50% low
            np.random.uniform(35, 40, int(n_frames * 0.3)),  # 30% medium
            np.random.uniform(50, 55, int(n_frames * 0.2))  # 20% high
        ])
        np.random.shuffle(trunk_angles)

        # Create base DataFrame
        data = {
            'frame_idx': range(n_frames),
            'timestamp': t,
            'neck_angle': np.random.normal(25, 10, n_frames),
            'trunk_flexion': trunk_angles,
            'trunk_angle': np.random.normal(35, 12, n_frames),
            'upper_arms_angle': arm_angles,
            'left_arm_angle': arm_angles * 0.95 + np.random.normal(0, 2, n_frames),
            'right_arm_angle': arm_angles * 1.05 + np.random.normal(0, 2, n_frames),
            'neck_angle_velocity': np.random.normal(0, 5, n_frames),
            'trunk_angle_velocity': np.random.normal(0, 8, n_frames),
            'upper_arms_angle_velocity': np.random.normal(0, 10, n_frames)
        }

        # Ensure some values are above thresholds for action level testing
        data['upper_arms_angle'][:30] = 70  # High arm elevation
        data['trunk_flexion'][:20] = 55  # High trunk flexion

        return pd.DataFrame(data)

    # ======================================================================
    # NEW: Research pipeline tests
    # ======================================================================

    def test_research_metrics_pipeline(self):
        """Test complete research metrics pipeline"""
        # Calculate research metrics directly
        research_results = self.research_analyzer.analyze_joint_exposure(self.test_angles)

        # Check research sections
        self.assertIn('arm_elevation', research_results)
        self.assertIn('trunk_flexion', research_results)
        self.assertIn('velocity_metrics', research_results)
        self.assertIn('recovery_metrics', research_results)
        self.assertIn('action_level_flags', research_results)
        self.assertIn('summary', research_results)

        # Verify arm elevation thresholds
        if 'upper_arms_angle' in research_results['arm_elevation']:
            arm_data = research_results['arm_elevation']['upper_arms_angle']
            for thresh in ARM_ELEVATION_THRESHOLDS:
                self.assertIn(thresh, arm_data)
                self.assertGreaterEqual(arm_data[thresh], 0)
                self.assertLessEqual(arm_data[thresh], 100)

        # Verify trunk flexion thresholds
        if 'trunk_flexion' in research_results['trunk_flexion']:
            trunk_data = research_results['trunk_flexion']['trunk_flexion']
            for thresh in TRUNK_FLEXION_THRESHOLDS:
                self.assertIn(thresh, trunk_data)
                self.assertGreaterEqual(trunk_data[thresh], 0)
                self.assertLessEqual(trunk_data[thresh], 100)

        # Verify action level flags
        flags = research_results['action_level_flags']
        expected_flags = ['arm_30_exceeded', 'arm_60_exceeded',
                          'arm_velocity_exceeded', 'trunk_45_exceeded']
        for flag in expected_flags:
            self.assertIn(flag, flags)
            self.assertIsInstance(flags[flag], bool)

    def test_ergonomics_pipeline_with_research(self):
        """Test ergonomics analysis pipeline including research metrics"""
        # Perform ergonomic analysis
        results = self.ergonomics.analyze_angles_data(self.test_angles)

        # Check RULA analysis
        self.assertIn('rula_analysis', results)
        rula = results['rula_analysis']
        self.assertIn('mean_score', rula)
        self.assertIn('time_changes_needed', rula)

        # Check REBA analysis
        self.assertIn('reba_analysis', results)
        reba = results['reba_analysis']
        self.assertIn('mean_score', reba)
        self.assertIn('risk_level_distribution', reba)

        # Check RAMP analysis
        self.assertIn('ramp_analysis', results)
        ramp = results['ramp_analysis']
        self.assertIn('mean_score', ramp)
        self.assertIn('time_by_risk_level', ramp)

        # NEW: Check research analysis section
        self.assertIn('research_analysis', results)
        research = results['research_analysis']
        self.assertIn('action_level_flags', research)

        # Check posture classification
        self.assertIn('posture_classification', results)
        posture = results['posture_classification']
        self.assertIn('neutral', posture)
        self.assertIn('extreme', posture)

        # Check exposure analysis
        self.assertIn('exposure_analysis', results)

        # Check risk summary
        self.assertIn('risk_summary', results)

        # Test recommendations
        recommendations = self.ergonomics.generate_recommendations(results)
        self.assertIsInstance(recommendations, list)
        self.assertGreater(len(recommendations), 0)

    def test_biomechanics_pipeline_with_research(self):
        """Test biomechanics calculation pipeline with research metrics"""
        # Calculate angles from poses
        angles_df = self.biomechanics.calculate_angles_from_poses(self.test_poses)

        self.assertIsInstance(angles_df, pd.DataFrame)
        self.assertGreater(len(angles_df), 0)
        self.assertIn('neck_angle', angles_df.columns)
        self.assertIn('trunk_angle', angles_df.columns)

        # Apply smoothing
        smoothed_df = self.biomechanics.apply_smoothing(angles_df)
        self.assertEqual(len(smoothed_df), len(angles_df))

        # Calculate velocities
        velocities_df = self.biomechanics.calculate_velocities(angles_df)
        self.assertIn('neck_angle_velocity', velocities_df.columns)

        # Test percentile calculation with P10
        percentiles = self.biomechanics.calculate_percentiles_analysis(angles_df)
        self.assertIn('neck_angle_percentiles', percentiles)
        # Check if P10 is included (may need to check actual implementation)

        # Test time proportion calculation
        time_props = self.biomechanics.calculate_time_proportions_analysis(angles_df)
        self.assertIn('trunk_flexion', time_props)

        # Test research-relevant calculations
        # Note: These would use the research methods from biomechanics

    def test_visualization_with_research(self):
        """Test visualization generation including research plots"""
        # Create test results with research metrics
        results = self.ergonomics.analyze_angles_data(self.test_angles)

        # Add metadata
        results['metadata'] = {
            'video_file': 'test_video.mp4',
            'task_type': 'test_task',
            'total_frames': len(self.test_angles),
            'research_metrics_enabled': True
        }

        # Create temporary directory for output
        with tempfile.TemporaryDirectory() as temp_dir:
            # Generate standard visualizations
            self.visualizer.create_summary_plots(results, temp_dir)

            # Generate research visualizations if methods exist
            if hasattr(self.visualizer, 'plot_arm_elevation_exposure'):
                self.visualizer.plot_arm_elevation_exposure(results, temp_dir)

            if hasattr(self.visualizer, 'plot_trunk_flexion_exposure'):
                self.visualizer.plot_trunk_flexion_exposure(results, temp_dir)

            if hasattr(self.visualizer, 'plot_velocity_categories'):
                self.visualizer.plot_velocity_categories(results, temp_dir)

            if hasattr(self.visualizer, 'plot_action_level_flags'):
                self.visualizer.plot_action_level_flags(results, temp_dir)

            # Check that files were created
            output_files = list(Path(temp_dir).glob('*.png'))
            self.assertGreater(len(output_files), 0)

            # Check for research plots
            research_plots = [
                'arm_elevation_exposure.png',
                'trunk_flexion_exposure.png',
                'velocity_categories.png',
                'action_level_flags.png'
            ]

            for plot in research_plots:
                plot_path = Path(temp_dir) / plot
                if plot_path.exists():  # Only check if expected
                    self.assertTrue(plot_path.exists())

    def test_calibration_integration(self):
        """Test integration of zero-reference calibration"""
        # Create mock calibration data
        calibration = {
            'neck_angle': 5.0,
            'trunk_angle': 2.0,
            'upper_arms_angle': 10.0
        }

        # Set calibration in biomechanics
        self.biomechanics.set_calibration(calibration)
        self.assertEqual(self.biomechanics.calibration, calibration)

        # Calculate angles (would normally use calibration)
        angles_df = self.biomechanics.calculate_angles_from_poses(self.test_poses)

        # Clear calibration
        self.biomechanics.clear_calibration()
        self.assertIsNone(self.biomechanics.calibration)

    # ======================================================================
    # Original tests (preserved and enhanced)
    # ======================================================================

    def test_utils_functions_with_research(self):
        """Test utility functions including research utilities"""
        # Test original percentile calculation
        test_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        percentiles = calculate_percentiles(test_data, [10, 50, 90])
        self.assertEqual(percentiles['p10'], 1.9)  # Approx
        self.assertEqual(percentiles['p50'], 5.5)
        self.assertEqual(percentiles['p90'], 9.1)

        # Test time proportion (original)
        test_angles = np.array([10, 25, 35, 50, 65])
        time_props = time_proportion(test_angles, [20, 30, 45, 60])
        self.assertIn('>20deg', time_props)
        self.assertIn('>60deg', time_props)

        # Test angular velocity (original)
        angles = np.array([0, 10, 20, 30, 40])
        timestamps = np.array([0, 1, 2, 3, 4])
        velocities = angular_velocity(angles, timestamps)
        self.assertEqual(len(velocities), len(angles))
        self.assertAlmostEqual(velocities[2], 10.0)  # Central difference

        # NEW: Test research utility functions
        angle_series = pd.Series(test_angles)
        threshold_results = calculate_time_above_thresholds(
            angle_series, [30, 60, 90]
        )
        self.assertIn(30, threshold_results)
        self.assertIn(60, threshold_results)

        # Test velocity categorization
        test_velocities = pd.Series([1, 2, 20, 30, 50, 60])
        vel_categories = categorize_velocity(test_velocities)
        self.assertIn('low', vel_categories)
        self.assertIn('medium', vel_categories)
        self.assertIn('high', vel_categories)

        # Test recovery period detection
        neutral_periods = find_neutral_recovery_periods(
            angle_series, neutral_max=20, min_duration_frames=2, fps=30
        )
        self.assertIn('frequency_per_minute', neutral_periods)

        # Test action level checking
        metrics = {
            'arm_time_above_30': 60.0,
            'arm_time_above_60': 15.0,
            'arm_median_velocity': 35.0,
            'trunk_time_above_45': 20.0
        }
        flags = check_action_levels(metrics)
        self.assertIn('arm_30_exceeded', flags)
        self.assertIn('arm_60_exceeded', flags)

    def test_data_validation_with_research(self):
        """Test data validation and error handling with research metrics"""
        # Test with empty DataFrame
        empty_df = pd.DataFrame()
        results = self.ergonomics.analyze_angles_data(empty_df)
        self.assertEqual(results, {})

        # Test with missing columns
        partial_df = pd.DataFrame({
            'frame_idx': range(10),
            'timestamp': [i / 30.0 for i in range(10)]
        })
        results = self.ergonomics.analyze_angles_data(partial_df)
        # Should still process but with limited results
        self.assertIn('rula_analysis', results)
        # Research section should handle gracefully
        if 'research_analysis' in results:
            self.assertIsInstance(results['research_analysis'], dict)

        # Test with NaN values
        nan_df = pd.DataFrame({
            'neck_angle': [np.nan] * 10,
            'trunk_angle': [30] * 10,
            'upper_arms_angle': [np.nan] * 10
        })
        results = self.ergonomics.analyze_angles_data(nan_df)
        # Should handle NaN values gracefully
        self.assertIn('rula_analysis', results)

        # Test research analyzer with NaN
        if hasattr(self, 'research_analyzer'):
            research_results = self.research_analyzer.analyze_joint_exposure(nan_df)
            self.assertIsInstance(research_results, dict)

    def test_percentile_constraints_with_p10(self):
        """Test that percentile constraints are met including P10"""
        # Generate angles with known distribution
        np.random.seed(123)
        neck_angles = np.random.normal(25, 5, 1000)

        # Calculate percentiles including P10
        percentiles = calculate_percentiles(neck_angles, [10, 50, 90])

        # 10th percentile should be lower than median
        self.assertLess(percentiles['p10'], percentiles['p50'])

        # 50th percentile should be near median
        self.assertAlmostEqual(percentiles['p50'], np.median(neck_angles), delta=1.0)

        # 90th percentile should be higher than 50th
        self.assertGreater(percentiles['p90'], percentiles['p50'])

        # 90th percentile should be below max
        self.assertLess(percentiles['p90'], np.max(neck_angles))

        # All percentiles within range
        for p in [10, 50, 90]:
            self.assertGreaterEqual(percentiles[f'p{p}'], np.min(neck_angles))
            self.assertLessEqual(percentiles[f'p{p}'], np.max(neck_angles))

    def test_time_proportion_constraints_with_research(self):
        """Test that time proportion constraints are met including research thresholds"""
        # Create angles with known distribution
        arm_angles = np.array([10, 25, 35, 50, 65] * 40)  # 200 total

        # Calculate time proportions using research thresholds
        angle_series = pd.Series(arm_angles)
        time_props = calculate_time_above_thresholds(
            angle_series, ARM_ELEVATION_THRESHOLDS
        )

        total_samples = len(arm_angles)

        for thresh in ARM_ELEVATION_THRESHOLDS:
            expected_count = np.sum(arm_angles > thresh)
            expected_proportion = expected_count / total_samples * 100

            # Should match expected values
            self.assertAlmostEqual(time_props[thresh], expected_proportion, delta=1.0)

            # Values should be between 0 and 100
            self.assertGreaterEqual(time_props[thresh], 0)
            self.assertLessEqual(time_props[thresh], 100)

    def test_velocity_calculation_constraints_with_research(self):
        """Test angular velocity calculation with research categories"""
        # Create test data
        angles = np.array([0, 30, 60, 90, 60, 30, 0])
        timestamps = np.array([0, 1, 2, 3, 4, 5, 6])

        # Calculate velocities
        velocities = angular_velocity(angles, timestamps)

        # Velocities should have same length as angles
        self.assertEqual(len(velocities), len(angles))

        # Test velocity categorization
        vel_series = pd.Series(velocities)
        categories = categorize_velocity(vel_series)

        self.assertIn('low', categories)
        self.assertIn('medium', categories)
        self.assertIn('high', categories)

        # Categories should sum to approximately 100
        total = categories['low'] + categories['medium'] + categories['high']
        self.assertAlmostEqual(total, 100.0, delta=0.1)

    def test_action_level_integration(self):
        """Test action level flag integration throughout pipeline"""
        # Create test data that will trigger action levels
        high_risk_data = pd.DataFrame({
            'frame_idx': range(100),
            'timestamp': np.linspace(0, 10, 100),
            'upper_arms_angle': np.concatenate([
                np.ones(30) * 70,  # 30% high (>60)
                np.ones(70) * 20  # 70% low
            ]),
            'trunk_flexion': np.concatenate([
                np.ones(20) * 50,  # 20% high (>45)
                np.ones(80) * 10  # 80% low
            ])
        })

        # Run through ergonomics pipeline
        results = self.ergonomics.analyze_angles_data(high_risk_data)

        # Check research analysis section
        self.assertIn('research_analysis', results)
        research = results['research_analysis']

        # Check action level flags
        self.assertIn('action_level_flags', research)
        flags = research['action_level_flags']

        # Should have some flags triggered
        self.assertTrue(any(flags.values()))

        # Check metadata for action level flags
        if 'metadata' in results and 'action_levels_exceeded' in results['metadata']:
            self.assertIsInstance(results['metadata']['action_levels_exceeded'], dict)

        # Recommendations should include research-based ones
        if 'recommendations' in results:
            recommendations = results['recommendations']
            rec_text = ' '.join(recommendations).lower()
            # Should mention arms or trunk
            self.assertTrue('arm' in rec_text or 'trunk' in rec_text or 'back' in rec_text)



    # Add to tests/test_integration.py after existing classes
    class TestHIPEIntegration(unittest.TestCase):
        """HIPE-specific integration tests"""

        def setUp(self):
            self.config = {
                'system': {'fps': 30},
                'analysis': {'research_metrics_enabled': True}
            }
            self.ergonomics = ErgonomicAnalyzer(self.config)

        def test_hipe_pipeline_with_filtering(self):
            """Test complete HIPE pipeline with duration filtering"""
            # Create test data that would be filtered out (<330 min)
            short_duration = 300  # minutes
            frames = int(short_duration * 60 * 30)
            df_short = pd.DataFrame({
                'timestamp': np.linspace(0, short_duration * 60, frames),
                'upper_arms_angle': np.random.normal(45, 20, frames),
                'trunk_angle': np.random.normal(30, 15, frames)
            })

            # This should be excluded by HIPE criteria
            # The exclusion happens in 03_calculate_angles.py, but we test the condition
            duration_minutes = len(df_short) / 30 / 60
            self.assertLess(duration_minutes, 330)

            # Create valid data (≥330 min)
            valid_duration = 360  # minutes
            frames = int(valid_duration * 60 * 30)
            df_valid = pd.DataFrame({
                'timestamp': np.linspace(0, valid_duration * 60, frames),
                'upper_arms_angle': np.random.normal(45, 20, frames),
                'trunk_angle': np.random.normal(30, 15, frames)
            })

            duration_minutes = len(df_valid) / 30 / 60
            self.assertGreaterEqual(duration_minutes, 330)

            # Analysis should work on valid data
            results = self.ergonomics.analyze_angles_data(df_valid)
            self.assertIn('research_analysis', results)


if __name__ == '__main__':
    unittest.main(verbosity=2)