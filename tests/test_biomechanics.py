"""
Unit tests for biomechanics module.
Tests joint angle calculations, velocity analysis, and movement characteristics.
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
from src.constants import JOINT_INDICES, JOINT_PAIRS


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

        # First 150 frames should be static
        self.assertTrue(result_df['is_static'].iloc[:140].all())
        # Later frames should not be static
        self.assertFalse(result_df['is_static'].iloc[200:].any())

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


if __name__ == '__main__':
    unittest.main()