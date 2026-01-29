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
from src.ergonomics import ErgonomicAnalyzer
from src.visualizer import ResultVisualizer
from src.utils import setup_logging, calculate_percentiles, time_proportion, angular_velocity

logger = setup_logging()


class TestIntegration(unittest.TestCase):
    """Integration tests for complete pipeline"""

    def setUp(self):
        self.config = {
            'system': {'fps': 30},
            'pose_estimation': {'min_detection_confidence': 0.5},
            'biomechanics': {'smoothing_window': 5},
            'analysis': {
                'percentile_levels': [50, 90],
                'time_thresholds': [20, 30, 45, 60]
            }
        }

        # Create test data
        self.test_poses = self.create_test_poses()
        self.test_angles = self.create_test_angles()

        # Initialize components
        self.biomechanics = BiomechanicsCalculator(self.config)
        self.ergonomics = ErgonomicAnalyzer(self.config)
        self.visualizer = ResultVisualizer(self.config)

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
                'frame_idx': i,
                'landmarks_3d': landmarks_3d,
                'confidence': {'average': 0.8},
                'timestamp': i / 30.0
            })

        return poses

    def create_test_angles(self):
        """Create synthetic angle data for testing"""
        np.random.seed(42)

        data = {
            'frame_idx': range(100),
            'timestamp': [i / 30.0 for i in range(100)],
            'neck_angle': np.random.normal(25, 10, 100),
            'trunk_flexion': np.random.normal(30, 15, 100),
            'trunk_angle': np.random.normal(35, 12, 100),
            'upper_arms_angle': np.random.normal(40, 20, 100),
            'neck_angle_velocity': np.random.normal(0, 5, 100),
            'trunk_angle_velocity': np.random.normal(0, 8, 100),
            'upper_arms_angle_velocity': np.random.normal(0, 10, 100)
        }

        # Ensure some values are above thresholds
        data['trunk_flexion'][:20] = 50  # Above 45 threshold
        data['neck_angle'][:10] = 40  # Above 30 threshold

        return pd.DataFrame(data)

    def test_biomechanics_pipeline(self):
        """Test biomechanics calculation pipeline"""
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

        # Test percentile calculation
        percentiles = self.biomechanics.calculate_percentiles_analysis(angles_df)
        self.assertIn('neck_angle_percentiles', percentiles)

        # Test time proportion calculation
        time_props = self.biomechanics.calculate_time_proportions_analysis(angles_df)
        self.assertIn('trunk_flexion', time_props)

    def test_ergonomics_pipeline(self):
        """Test ergonomics analysis pipeline"""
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

    def test_utils_functions(self):
        """Test utility functions"""
        # Test percentile calculation
        test_data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        percentiles = calculate_percentiles(test_data, [50, 90])
        self.assertEqual(percentiles['p50'], 5.5)
        self.assertEqual(percentiles['p90'], 9.1)

        # Test time proportion
        test_angles = np.array([10, 25, 35, 50, 65])
        time_props = time_proportion(test_angles, [20, 30, 45, 60])
        self.assertIn('>20deg', time_props)
        self.assertIn('>60deg', time_props)

        # Test angular velocity
        angles = np.array([0, 10, 20, 30, 40])
        timestamps = np.array([0, 1, 2, 3, 4])
        velocities = angular_velocity(angles, timestamps)
        self.assertEqual(len(velocities), len(angles))
        self.assertAlmostEqual(velocities[2], 10.0)  # Central difference

    def test_visualization(self):
        """Test visualization generation"""
        # Create test results
        results = self.ergonomics.analyze_angles_data(self.test_angles)

        # Add metadata
        results['metadata'] = {
            'video_file': 'test_video.mp4',
            'task_type': 'test_task',
            'total_frames': 100
        }

        # Create temporary directory for output
        with tempfile.TemporaryDirectory() as temp_dir:
            # Generate visualizations
            self.visualizer.create_summary_plots(results, temp_dir)

            # Check that files were created
            output_files = list(Path(temp_dir).glob('*.png'))
            self.assertGreater(len(output_files), 0)

            expected_files = [
                'percentile_analysis.png',
                'time_proportions.png',
                'movement_speeds.png',
                'risk_assessment.png',
                'complete_summary.png'
            ]

            for file in expected_files:
                file_path = Path(temp_dir) / file
                self.assertTrue(file_path.exists(), f"File not found: {file}")

    def test_data_validation(self):
        """Test data validation and error handling"""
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

        # Test with NaN values
        nan_df = pd.DataFrame({
            'neck_angle': [np.nan] * 10,
            'trunk_angle': [30] * 10
        })
        results = self.ergonomics.analyze_angles_data(nan_df)
        # Should handle NaN values gracefully
        self.assertIn('rula_analysis', results)

    def test_percentile_constraints(self):
        """Test that percentile constraints are met"""
        # Generate angles with known distribution
        np.random.seed(123)
        neck_angles = np.random.normal(25, 5, 1000)

        # Calculate percentiles
        percentiles = calculate_percentiles(neck_angles, [50, 90])

        # 50th percentile should be near median
        self.assertAlmostEqual(percentiles['p50'], np.median(neck_angles), delta=1.0)

        # 90th percentile should be higher than 50th
        self.assertGreater(percentiles['p90'], percentiles['p50'])

        # 90th percentile should be below max
        self.assertLess(percentiles['p90'], np.max(neck_angles))

    def test_time_proportion_constraints(self):
        """Test that time proportion constraints are met"""
        # Create angles with known distribution
        trunk_angles = np.array([10, 25, 35, 50, 65] * 20)  # 100 total

        # Calculate time proportions
        time_props = time_proportion(trunk_angles, [20, 30, 45, 60])

        # Proportions should sum to meaningful values
        total_samples = len(trunk_angles)

        for threshold, data in time_props.items():
            threshold_value = float(threshold.replace('>', '').replace('deg', ''))
            expected_count = np.sum(trunk_angles > threshold_value)

            # Count should match
            self.assertEqual(data['count'], expected_count)

            # Proportion should be count / total
            expected_proportion = expected_count / total_samples
            self.assertAlmostEqual(data['proportion'], expected_proportion)

            # Percentage should be proportion * 100
            self.assertAlmostEqual(data['percentage'], expected_proportion * 100)

            # Values should be between 0 and 100
            self.assertGreaterEqual(data['percentage'], 0)
            self.assertLessEqual(data['percentage'], 100)

    def test_velocity_calculation_constraints(self):
        """Test angular velocity calculation constraints"""
        # Create test data
        angles = np.array([0, 30, 60, 90, 60, 30, 0])
        timestamps = np.array([0, 1, 2, 3, 4, 5, 6])

        # Calculate velocities
        velocities = angular_velocity(angles, timestamps)

        # Velocities should have same length as angles
        self.assertEqual(len(velocities), len(angles))

        # First and last velocities should use forward/backward difference
        self.assertAlmostEqual(velocities[0], 30.0)  # (30-0)/1
        self.assertAlmostEqual(velocities[-1], -30.0)  # (0-30)/1

        # Interior points should use central difference
        self.assertAlmostEqual(velocities[2], 30.0)  # (90-30)/(3-1)

        # With constant timestamps, velocities should reflect angle changes
        for i in range(1, len(angles) - 1):
            expected_velocity = (angles[i + 1] - angles[i - 1]) / (timestamps[i + 1] - timestamps[i - 1])
            self.assertAlmostEqual(velocities[i], expected_velocity)


if __name__ == '__main__':
    unittest.main(verbosity=2)