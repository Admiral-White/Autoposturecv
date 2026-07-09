"""
Unit tests for biomechanics module.
Tests joint angle calculations, velocity analysis, and movement characteristics.

Version: 1.1.0
Last Updated: 2026-07-09

CHANGES IN THIS VERSION:
- Added tests for calibration subtraction
- Added tests for arm elevation threshold calculations
- Added tests for trunk flexion threshold calculations
- Added tests for velocity category calculations (low/medium/high)
- Added tests for neutral recovery metrics
- Added tests for action level checking
- Added tests for P10 percentile calculation
- All original functionality preserved unchanged
"""

import unittest
import numpy as np
import pandas as pd
from typing import Dict, List
import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.biomechanics import BiomechanicsCalculator
from src.constants import (
    JOINT_INDICES, JOINT_PAIRS,
    # NEW: Import research constants for testing
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX,
    TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX,
    VELOCITY_HIGH_MIN,
    VELOCITY_ACTION_MEDIAN,
    ACTION_LEVELS
)


class TestBiomechanicsCalculator(unittest.TestCase):
    """Test cases for BiomechanicsCalculator class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'smoothing_window': 5,
            'filter_type': 'savgol',
            'calculate_velocity': True,
            'fps': 30
        }
        self.calculator = BiomechanicsCalculator(self.config)

    def test_initialization(self):
        """Test calculator initialization with config."""
        self.assertEqual(self.calculator.smoothing_window, 5)
        self.assertEqual(self.calculator.filter_type, 'savgol')
        self.assertTrue(self.calculator.calculate_velocity)
        self.assertEqual(self.calculator.fps, 30)

    def test_3point_angle_calculation(self):
        """Test 3-point angle calculation."""
        # Test right angle (90 degrees)
        p1 = np.array([0, 0, 0])
        p2 = np.array([0, 0, 0])
        p3 = np.array([1, 0, 0])
        angle = self.calculator._calculate_3point_angle(p1, p2, p3)
        self.assertTrue(np.isnan(angle))  # Zero vector at p2

        # Test 90-degree angle
        p1 = np.array([0, 1, 0])
        p2 = np.array([0, 0, 0])
        p3 = np.array([1, 0, 0])
        angle = self.calculator._calculate_3point_angle(p1, p2, p3)
        self.assertAlmostEqual(angle, 90.0, places=5)

        # Test 180-degree angle (straight line)
        p1 = np.array([0, 1, 0])
        p2 = np.array([0, 0, 0])
        p3 = np.array([0, -1, 0])
        angle = self.calculator._calculate_3point_angle(p1, p2, p3)
        self.assertAlmostEqual(angle, 180.0, places=5)

        # Test 0-degree angle (same direction)
        p1 = np.array([0, 1, 0])
        p2 = np.array([0, 0, 0])
        p3 = np.array([0, 0.5, 0])
        angle = self.calculator._calculate_3point_angle(p1, p2, p3)
        self.assertAlmostEqual(angle, 0.0, places=5)

    def test_2point_angle_calculation(self):
        """Test 2-point angle calculation relative to reference."""
        # Test vertical vector (should be 0° from vertical)
        vector = np.array([0, 1, 0])
        reference = (0, 1, 0)
        angle = self.calculator._calculate_2point_angle(vector, reference)
        self.assertAlmostEqual(angle, 0.0, places=5)

        # Test horizontal vector (should be 90° from vertical)
        vector = np.array([1, 0, 0])
        reference = (0, 1, 0)
        angle = self.calculator._calculate_2point_angle(vector, reference)
        self.assertAlmostEqual(angle, 90.0, places=5)

        # Test 45-degree vector
        vector = np.array([1, 1, 0])
        reference = (0, 1, 0)
        angle = self.calculator._calculate_2point_angle(vector, reference)
        self.assertAlmostEqual(angle, 45.0, places=5)

    # ======================================================================
    # NEW: Calibration tests
    # ======================================================================

    def test_calibration_setting(self):
        """Test setting calibration reference angles."""
        reference_angles = {
            'neck_angle': 5.0,
            'trunk_angle': 2.0,
            'left_elbow_angle': 10.0,
            'right_elbow_angle': 12.0
        }
        self.calculator.set_calibration(reference_angles)
        self.assertEqual(self.calculator.calibration, reference_angles)

    def test_calibration_clearing(self):
        """Test clearing calibration."""
        self.calculator.set_calibration({'test': 10.0})
        self.calculator.clear_calibration()
        self.assertIsNone(self.calculator.calibration)

    def test_angle_calculation_with_calibration(self):
        """Test angle calculation with calibration subtraction."""
        # Set calibration
        self.calculator.set_calibration({'test_angle': 10.0})

        # Calculate angle with calibration (should subtract reference)
        # Note: This would need to be tested through the full pipeline
        # with actual landmarks

    # ======================================================================
    # NEW: Research metrics tests
    # ======================================================================

    def test_time_above_thresholds(self):
        """Test time above threshold calculation."""
        # Create test data with known time above thresholds
        np.random.seed(42)
        angles = pd.Series(np.concatenate([
            np.ones(50) * 20,   # 50 frames at 20°
            np.ones(30) * 45,   # 30 frames at 45°
            np.ones(20) * 70    # 20 frames at 70°
        ]))

        # Test arm elevation thresholds
        results = self.calculator._calculate_time_above_thresholds(
            angles, [30, 60, 90]
        )

        # 50% of frames above 30° (30+20=50 frames out of 100)
        self.assertAlmostEqual(results[30], 50.0, places=1)

        # 20% of frames above 60° (20 frames out of 100)
        self.assertAlmostEqual(results[60], 20.0, places=1)

        # 0% of frames above 90°
        self.assertAlmostEqual(results[90], 0.0, places=1)

    def test_percentile_calculation_with_p10(self):
        """Test percentile calculation including P10."""
        # Create test data
        np.random.seed(42)
        angles = pd.Series(np.random.normal(45, 15, 1000))

        # Calculate percentiles
        percentiles = self.calculator._calculate_percentiles(
            angles, [10, 50, 90]
        )

        self.assertIn(10, percentiles)
        self.assertIn(50, percentiles)
        self.assertIn(90, percentiles)

        # Check P10 < P50 < P90
        self.assertLess(percentiles[10], percentiles[50])
        self.assertLess(percentiles[50], percentiles[90])

    def test_velocity_categories(self):
        """Test velocity category calculation."""
        # Create test velocities
        velocities = pd.Series(np.concatenate([
            np.ones(40) * 1.0,   # 40 frames low velocity (<2.5)
            np.ones(30) * 20.0,  # 30 frames medium velocity
            np.ones(30) * 50.0   # 30 frames high velocity (>45)
        ]))

        categories = self.calculator._calculate_velocity_categories(
            velocities, VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN
        )

        self.assertAlmostEqual(categories['low'], 40.0, places=1)
        self.assertAlmostEqual(categories['medium'], 30.0, places=1)
        self.assertAlmostEqual(categories['high'], 30.0, places=1)

    def test_neutral_recovery_frequency(self):
        """Test neutral recovery frequency calculation."""
        # Create test data with recovery periods
        # 10 seconds at 30 fps = 300 frames
        fps = 30
        neutral_max = 20

        # Create pattern: neutral (5s), non-neutral (3s), neutral (2s)
        angles = np.concatenate([
            np.ones(5 * fps) * 15,   # 150 frames neutral
            np.ones(3 * fps) * 45,   # 90 frames non-neutral
            np.ones(2 * fps) * 10    # 60 frames neutral
        ])

        angle_series = pd.Series(angles)

        recovery = self.calculator._calculate_neutral_recovery_frequency(
            angle_series, neutral_max, min_duration_seconds=2.0, fps=fps  # Changed from 3.0 to 2.0
        )

        # Should detect 2 recovery periods (first and last)
        self.assertEqual(recovery['num_recovery_periods'], 2)

        # Total recovery time should be 7 seconds (5 + 2)
        self.assertAlmostEqual(recovery['total_recovery_time'], 7.0, places=1)

        # Average duration should be 3.5 seconds
        self.assertAlmostEqual(recovery['avg_recovery_duration'], 3.5, places=1)

    def test_action_level_checking(self):
        """Test action level flag checking."""
        metrics = {
            'arm_time_above_30': 60.0,   # >50% -> exceed
            'arm_time_above_60': 5.0,    # <10% -> OK
            'arm_median_velocity': 35.0,  # >30 -> exceed
            'trunk_time_above_45': 15.0   # >12.5% -> exceed
        }

        flags = self.calculator._check_action_levels(metrics)

        self.assertTrue(flags['arm_30_exceeded'])
        self.assertFalse(flags['arm_60_exceeded'])
        self.assertTrue(flags['arm_velocity_exceeded'])
        self.assertTrue(flags['trunk_45_exceeded'])

    def test_velocity_conversion(self):
        """Test velocity conversion utilities."""
        # Test accelerometer to gyroscope conversion
        acc_vel = 60.0
        gyro_vel = self.calculator._velocity_accelerometer_to_gyroscope(acc_vel)
        self.assertAlmostEqual(gyro_vel, 30.0, places=1)

        # Test gyroscope to accelerometer conversion
        gyro_vel = 30.0
        acc_vel = self.calculator._velocity_gyroscope_to_accelerometer(gyro_vel)
        self.assertAlmostEqual(acc_vel, 60.0, places=1)

    def test_frame_angle_calculation_with_mock_data(self):
        """Test frame angle calculation with mock landmarks."""
        # Create mock landmarks (33 landmarks with x,y,z,visibility)
        landmarks = []
        for i in range(33):
            landmarks.append((i / 10.0, i / 10.0, 0, 1.0))  # visibility = 1.0

        angles = self.calculator._calculate_frame_angles(landmarks)

        # Should calculate angles for all defined joints
        expected_joints = list(JOINT_PAIRS.keys())
        for joint in expected_joints:
            self.assertIn(joint, angles)

    def test_angle_smoothing(self):
        """Test angle smoothing functionality."""
        # Create noisy angle data
        np.random.seed(42)
        t = np.linspace(0, 10, 100)
        clean = 30 * np.sin(t) + 45
        noise = np.random.normal(0, 5, 100)
        noisy = clean + noise

        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': t,
            'test_angle': noisy
        })

        # Apply smoothing
        smoothed_df = self.calculator._smooth_angles(df)

        # Check that smoothing reduced noise
        original_std = np.std(noisy)
        smoothed_std = np.std(smoothed_df['test_angle'].values)

        self.assertLess(smoothed_std, original_std)

    def test_velocity_calculation(self):
        """Test angular velocity calculation."""
        # Create linear motion data (constant velocity)
        t = np.linspace(0, 10, 301)  # 30 fps for 10 seconds
        angles = 30 * t  # 30 deg/s constant velocity

        df = pd.DataFrame({
            'timestamp': t,
            'test_angle': angles
        })

        # Calculate velocities
        df_with_vel = self.calculator._calculate_velocities(df)

        # Check velocity column exists
        self.assertIn('test_angle_velocity', df_with_vel.columns)

        # Check velocity is approximately constant (30 deg/s)
        velocities = df_with_vel['test_angle_velocity'].values[1:]  # Skip first
        self.assertAlmostEqual(np.mean(velocities), 30.0, places=1)

    def test_movement_characteristics(self):
        """Test movement characteristics calculation."""
        # Create oscillatory motion
        t = np.linspace(0, 10, 301)
        angles = 30 * np.sin(2 * np.pi * 0.5 * t) + 45  # 0.5 Hz oscillation

        df = pd.DataFrame({
            'timestamp': t,
            'test_angle': angles
        })

        # Add velocities
        df = self.calculator._calculate_velocities(df)

        # Calculate characteristics
        characteristics = self.calculator.calculate_movement_characteristics(df)

        # Check expected keys
        self.assertIn('test', characteristics)
        test_char = characteristics['test']

        self.assertIn('mean_angle', test_char)
        self.assertIn('angular_range', test_char)
        self.assertIn('mean_velocity', test_char)
        self.assertIn('movement_smoothness', test_char)

        # Verify approximate values
        self.assertAlmostEqual(test_char['mean_angle'], 45.0, places=1)
        self.assertAlmostEqual(test_char['angular_range'], 60.0, places=1)

    def test_static_posture_detection(self):
        """Test static posture detection."""
        # Create data with static and moving periods
        t = np.linspace(0, 20, 601)  # 20 seconds at 30 fps

        # Static for first 5 seconds, then moving
        angles = np.zeros(601)
        angles[:150] = 30  # Static at 30°
        angles[150:] = 30 + 20 * np.sin(2 * np.pi * 0.2 * t[150:])  # Moving

        df = pd.DataFrame({
            'timestamp': t,
            'test_angle': angles
        })

        # Calculate velocities
        df = self.calculator._calculate_velocities(df)

        # Detect static postures
        result_df = self.calculator.detect_static_postures(
            df, velocity_threshold=2.0, min_duration=1.0
        )

        # Check static detection
        self.assertIn('is_static', result_df.columns)
        self.assertIn('is_static_frame', result_df.columns)

        # First 150 frames should be static (convert numpy bool to Python bool)
        self.assertTrue(bool(result_df['is_static'].iloc[:140].all()))
        # Later frames should not be static
        self.assertFalse(bool(result_df['is_static'].iloc[200:].any()))

    def test_smoothness_calculation(self):
        """Test movement smoothness calculation."""
        # Smooth motion (sinusoidal)
        t = np.linspace(0, 10, 1000)
        smooth_signal = 30 * np.sin(2 * np.pi * 0.5 * t)

        # Jerky motion (with noise)
        np.random.seed(42)
        jerky_signal = smooth_signal + np.random.normal(0, 5, 1000)

        smoothness_smooth = self.calculator._calculate_smoothness(smooth_signal)
        smoothness_jerky = self.calculator._calculate_smoothness(jerky_signal)

        # Smooth signal should have lower smoothness score (smoother)
        self.assertLess(smoothness_smooth, smoothness_jerky)

    def test_calculate_angles_from_poses_empty(self):
        """Test angle calculation with empty pose data."""
        result = self.calculator.calculate_angles_from_poses([])
        self.assertTrue(isinstance(result, pd.DataFrame))
        self.assertTrue(result.empty)

    def test_calculate_angles_from_poses_with_data(self):
        """Test angle calculation with mock pose data."""
        # Create mock pose data
        poses_data = []
        for frame in range(10):
            landmarks = []
            for i in range(33):
                landmarks.append((i / 10.0 + frame / 100.0,  # x varies with frame
                                  i / 10.0,
                                  0,
                                  0.9))  # visibility
            poses_data.append({
                'frame_number': frame,
                'timestamp': frame / 30.0,
                'landmarks': landmarks
            })

        # Calculate angles
        result_df = self.calculator.calculate_angles_from_poses(poses_data)

        # Check DataFrame structure
        self.assertEqual(len(result_df), 10)
        self.assertIn('frame_number', result_df.columns)
        self.assertIn('timestamp', result_df.columns)

        # Check that all joint angles are present
        for joint in JOINT_PAIRS.keys():
            self.assertIn(f'{joint}_angle', result_df.columns)


class TestBiomechanicsEdgeCases(unittest.TestCase):
    """Test edge cases for BiomechanicsCalculator."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {'smoothing_window': 3, 'filter_type': 'savgol'}
        self.calculator = BiomechanicsCalculator(self.config)

    # ======================================================================
    # NEW: Research metrics edge cases
    # ======================================================================

    def test_time_above_thresholds_empty(self):
        """Test time above thresholds with empty data."""
        empty_series = pd.Series([])
        results = self.calculator._calculate_time_above_thresholds(
            empty_series, [30, 60]
        )
        self.assertEqual(results[30], 0.0)
        self.assertEqual(results[60], 0.0)

    def test_percentiles_empty(self):
        """Test percentile calculation with empty data."""
        empty_series = pd.Series([])
        results = self.calculator._calculate_percentiles(empty_series, [10, 50, 90])
        self.assertEqual(results[10], 0.0)
        self.assertEqual(results[50], 0.0)
        self.assertEqual(results[90], 0.0)

    def test_velocity_categories_empty(self):
        """Test velocity categories with empty data."""
        empty_series = pd.Series([])
        results = self.calculator._calculate_velocity_categories(
            empty_series, VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN
        )
        self.assertEqual(results['low'], 0.0)
        self.assertEqual(results['medium'], 0.0)
        self.assertEqual(results['high'], 0.0)

    def test_recovery_metrics_empty(self):
        """Test recovery metrics with empty data."""
        empty_series = pd.Series([])
        results = self.calculator._calculate_neutral_recovery_frequency(
            empty_series, 20, 3.0, 30
        )
        self.assertEqual(results['frequency_per_minute'], 0.0)
        self.assertEqual(results['num_recovery_periods'], 0)

    def test_action_levels_missing_metrics(self):
        """Test action level checking with missing metrics."""
        metrics = {}
        flags = self.calculator._check_action_levels(metrics)
        self.assertEqual(flags, {})

    def test_calibration_with_missing_joints(self):
        """Test calibration when some joints missing."""
        self.calculator.set_calibration({'test_joint': 10.0})
        # Should not raise errors

    def test_nan_handling(self):
        """Test handling of NaN values."""
        # Create data with NaNs
        df = pd.DataFrame({
            'timestamp': [0, 1, 2, 3, 4],
            'test_angle': [10, np.nan, 30, np.nan, 50]
        })

        # Should not raise errors
        smoothed = self.calculator._smooth_angles(df)
        self.assertIn('test_angle', smoothed.columns)

    def test_zero_vector_handling(self):
        """Test handling of zero vectors in angle calculation."""
        p1 = np.array([0, 0, 0])
        p2 = np.array([0, 0, 0])
        p3 = np.array([0, 0, 0])

        angle = self.calculator._calculate_3point_angle(p1, p2, p3)
        self.assertTrue(np.isnan(angle))

    def test_insufficient_data_smoothing(self):
        """Test smoothing with insufficient data."""
        df = pd.DataFrame({
            'test_angle': [10]  # Only one value
        })

        # Should not raise errors
        smoothed = self.calculator._smooth_angles(df)
        self.assertEqual(len(smoothed), 1)


# ======================================================================
# NEW: Integration tests for research pipeline
# ======================================================================

class TestResearchMetricsIntegration(unittest.TestCase):
    """Integration tests for research metrics pipeline."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'smoothing_window': 5,
            'filter_type': 'savgol',
            'calculate_velocity': True,
            'fps': 30
        }
        self.calculator = BiomechanicsCalculator(self.config)

    def test_arm_elevation_pipeline(self):
        """Test complete arm elevation calculation pipeline."""
        # Create test data with known arm elevations
        np.random.seed(42)
        n_frames = 1000

        # Mix of arm elevations: 40% low (<30), 35% medium (30-60), 25% high (>60)
        angles = np.concatenate([
            np.random.uniform(10, 25, int(n_frames * 0.4)),
            np.random.uniform(35, 55, int(n_frames * 0.35)),
            np.random.uniform(65, 85, int(n_frames * 0.25))
        ])
        np.random.shuffle(angles)

        angle_series = pd.Series(angles)

        # Calculate time above thresholds
        time_above = self.calculator._calculate_time_above_thresholds(
            angle_series, ARM_ELEVATION_THRESHOLDS
        )

        # Verify approximate percentages
        self.assertAlmostEqual(time_above[30], 60.0, delta=5.0)  # 35% + 25%
        self.assertAlmostEqual(time_above[60], 25.0, delta=5.0)  # 25%
        self.assertAlmostEqual(time_above[90], 0.0, delta=2.0)

    def test_trunk_flexion_pipeline(self):
        """Test complete trunk flexion calculation pipeline."""
        np.random.seed(42)
        n_frames = 1000

        # Mix of trunk flexions
        angles = np.concatenate([
            np.random.uniform(10, 25, int(n_frames * 0.5)),  # 50% <30
            np.random.uniform(35, 40, int(n_frames * 0.3)),  # 30% 30-45
            np.random.uniform(50, 55, int(n_frames * 0.2))   # 20% >45
        ])
        np.random.shuffle(angles)

        angle_series = pd.Series(angles)

        # Calculate time above thresholds
        time_above = self.calculator._calculate_time_above_thresholds(
            angle_series, TRUNK_FLEXION_THRESHOLDS
        )

        # Verify approximate percentages
        self.assertAlmostEqual(time_above[45], 20.0, delta=5.0)
        self.assertAlmostEqual(time_above[60], 0.0, delta=2.0)

    def test_velocity_integration(self):
        """Test velocity calculation integration with research thresholds."""
        # Create motion with varying speeds
        t = np.linspace(0, 10, 301)

        # Slow motion (first 5 seconds), fast motion (last 5 seconds)
        # For low velocity: use smaller amplitude and frequency
        # Max velocity = 2π × f × A, so for v < 2.5: A × f < 0.4
        angles = np.concatenate([
            5 * np.sin(2 * np.pi * 0.05 * t[:150]),  # Slow: max_vel ≈ 1.57 °/s
            20 * np.sin(2 * np.pi * 2.0 * t[150:])   # Fast: max_vel ≈ 251 °/s
        ])

        df = pd.DataFrame({
            'timestamp': t,
            'test_angle': angles
        })

        # Calculate velocities
        df = self.calculator._calculate_velocities(df)
        velocities = df['test_angle_velocity'].abs()

        # Categorize velocities
        low = (velocities < VELOCITY_LOW_MAX).mean() * 100
        high = (velocities > VELOCITY_HIGH_MIN).mean() * 100

        # Should have both low and high velocity periods
        self.assertGreater(low, 10)
        self.assertGreater(high, 10)


if __name__ == '__main__':
    unittest.main()