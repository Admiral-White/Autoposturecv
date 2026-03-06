"""
Unit tests for ergonomics module.
Tests RULA, REBA, RAMP assessments and ErgonomicAnalyzer.
"""

import unittest
import numpy as np
import pandas as pd
from typing import Dict, List
import sys
import os
from unittest.mock import Mock, patch

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ergonomics import (
    RiskAssessor, RULAAssessor, REBAAssessor,
    RAMPAssessor, ErgonomicAnalyzer
)
from src.constants import (
    ANGLE_THRESHOLDS, RULA_SCORING, REBA_SCORING, RAMP_THRESHOLDS
)


class TestRiskAssessor(unittest.TestCase):
    """Test cases for base RiskAssessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {'thresholds': {}}
        self.assessor = RiskAssessor(self.config)

    def test_posture_classification(self):
        """Test posture classification."""
        angles = {
            'neck_angle': 10,
            'trunk_angle': 25,
            'upper_arms_angle': 50,
            'left_elbow_angle': 80,
            'right_elbow_angle': 90
        }

        classifications = self.assessor.classify_posture(angles)

        self.assertEqual(classifications.get('neck'), 'neutral')
        self.assertEqual(classifications.get('trunk'), 'moderate')
        self.assertEqual(classifications.get('upper_arms'), 'high')
        self.assertIn('left_elbow', classifications)
        self.assertIn('right_elbow', classifications)

    def test_exposure_index_calculation(self):
        """Test exposure index calculation."""
        # Create test DataFrame
        df = pd.DataFrame({
            'neck_angle': [10, 25, 35, 45, 55, 30, 20, 15]
        })

        exposure = self.assessor.calculate_exposure_index(df, 'neck', 30)

        # Should be > 0 (some time above 30°)
        self.assertGreater(exposure, 0)
        self.assertLessEqual(exposure, 1.0)


class TestRULAAssessor(unittest.TestCase):
    """Test cases for RULAAssessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {'thresholds': {}}
        self.assessor = RULAAssessor(self.config)

    def test_upper_arm_scoring(self):
        """Test upper arm scoring."""
        # Test neutral
        angles = {'left_shoulder_abduction_angle': 10}
        score = self.assessor._score_upper_arm(angles)
        self.assertEqual(score, 0)  # Should be 0 after subtracting base

        # Test moderate
        angles = {'left_shoulder_abduction_angle': 30}
        score = self.assessor._score_upper_arm(angles)
        self.assertEqual(score, 1)

        # Test high
        angles = {'left_shoulder_abduction_angle': 60}
        score = self.assessor._score_upper_arm(angles)
        self.assertEqual(score, 2)

        # Test extreme
        angles = {'left_shoulder_abduction_angle': 100}
        score = self.assessor._score_upper_arm(angles)
        self.assertEqual(score, 3)

    def test_forearm_scoring(self):
        """Test forearm (elbow) scoring."""
        # Test ideal range
        angles = {'left_elbow_angle': 80}
        score = self.assessor._score_forearm(angles)
        self.assertEqual(score, 0)

        # Test flexed
        angles = {'left_elbow_angle': 30}
        score = self.assessor._score_forearm(angles)
        self.assertEqual(score, 1)

        # Test extended
        angles = {'left_elbow_angle': 120}
        score = self.assessor._score_forearm(angles)
        self.assertEqual(score, 1)

    def test_wrist_scoring(self):
        """Test wrist scoring."""
        # Test neutral
        angles = {'left_wrist_angle': 0}
        score = self.assessor._score_wrist(angles)
        self.assertEqual(score, 0)

        # Test flexion
        angles = {'left_wrist_angle': 30}
        score = self.assessor._score_wrist(angles)
        self.assertEqual(score, 1)

        # Test extension
        angles = {'left_wrist_angle': -30}
        score = self.assessor._score_wrist(angles)
        self.assertEqual(score, 1)

        # Test extreme
        angles = {'left_wrist_angle': 60}
        score = self.assessor._score_wrist(angles)
        self.assertEqual(score, 2)

    def test_neck_scoring(self):
        """Test neck scoring."""
        # Test neutral
        angles = {'neck_angle': 5}
        score = self.assessor._score_neck(angles)
        self.assertEqual(score, 0)

        # Test moderate
        angles = {'neck_angle': 20}
        score = self.assessor._score_neck(angles)
        self.assertEqual(score, 1)

        # Test high
        angles = {'neck_angle': 40}
        score = self.assessor._score_neck(angles)
        self.assertEqual(score, 2)

    def test_trunk_scoring(self):
        """Test trunk scoring."""
        # Test neutral
        angles = {'trunk_angle': 5}
        score = self.assessor._score_trunk(angles)
        self.assertEqual(score, 0)

        # Test moderate
        angles = {'trunk_angle': 30}
        score = self.assessor._score_trunk(angles)
        self.assertEqual(score, 1)

        # Test high
        angles = {'trunk_angle': 50}
        score = self.assessor._score_trunk(angles)
        self.assertEqual(score, 2)

        # Test extreme
        angles = {'trunk_angle': 70}
        score = self.assessor._score_trunk(angles)
        self.assertEqual(score, 3)

    def test_complete_rula_score(self):
        """Test complete RULA score calculation."""
        angles = {
            'left_shoulder_abduction_angle': 60,  # High
            'right_shoulder_abduction_angle': 60,
            'left_elbow_angle': 80,  # Ideal
            'right_elbow_angle': 80,
            'left_wrist_angle': 0,  # Neutral
            'right_wrist_angle': 0,
            'neck_angle': 20,  # Moderate
            'trunk_angle': 30  # Moderate
        }

        score = self.assessor.calculate_rula_score(angles)

        # Should be in reasonable range
        self.assertGreaterEqual(score, 1)
        self.assertLessEqual(score, 7)

    def test_table_c_combination(self):
        """Test Table C combination."""
        # Test various combinations
        self.assertEqual(self.assessor._get_combined_score(1, 1), 1)
        self.assertEqual(self.assessor._get_combined_score(3, 3), 3)
        self.assertEqual(self.assessor._get_combined_score(6, 6), 7)

    def test_time_series_analysis(self):
        """Test time series analysis."""
        # Create test DataFrame
        df = pd.DataFrame({
            'left_shoulder_abduction_angle': [10, 20, 30, 40, 50],
            'right_shoulder_abduction_angle': [10, 20, 30, 40, 50],
            'neck_angle': [5, 10, 15, 20, 25],
            'trunk_angle': [5, 10, 15, 20, 25]
        })

        results = self.assessor.analyze_time_series(df)

        self.assertIn('mean_score', results)
        self.assertIn('score_distribution', results)
        self.assertIn('time_acceptable', results)


class TestREBAAssessor(unittest.TestCase):
    """Test cases for REBAAssessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {'thresholds': {}}
        self.assessor = REBAAssessor(self.config)

    def test_trunk_scoring_reba(self):
        """Test trunk scoring for REBA."""
        # Test neutral
        angles = {'trunk_angle': 5}
        score = self.assessor._score_reba_trunk(angles)
        self.assertEqual(score, 1)

        # Test moderate
        angles = {'trunk_angle': 30}
        score = self.assessor._score_reba_trunk(angles)
        self.assertEqual(score, 2)

        # Test high
        angles = {'trunk_angle': 50}
        score = self.assessor._score_reba_trunk(angles)
        self.assertEqual(score, 3)

    def test_neck_scoring_reba(self):
        """Test neck scoring for REBA."""
        # Test neutral
        angles = {'neck_angle': 10}
        score = self.assessor._score_reba_neck(angles)
        self.assertEqual(score, 1)

        # Test flexed
        angles = {'neck_angle': 30}
        score = self.assessor._score_reba_neck(angles)
        self.assertEqual(score, 2)

    def test_leg_scoring_reba(self):
        """Test leg scoring for REBA."""
        # Test bilateral weight bearing
        angles = {
            'left_knee_angle': 5,
            'right_knee_angle': 5
        }
        score = self.assessor._score_reba_legs(angles)
        self.assertEqual(score, 1)

        # Test kneeling
        angles = {
            'left_knee_angle': 100,
            'right_knee_angle': 100,
            'left_ankle_angle': 40,
            'right_ankle_angle': 40
        }
        score = self.assessor._score_reba_legs(angles)
        self.assertEqual(score, 3)

    def test_upper_arm_scoring_reba(self):
        """Test upper arm scoring for REBA."""
        # Test neutral
        angles = {'left_shoulder_abduction_angle': 10}
        score = self.assessor._score_reba_upper_arms(angles)
        self.assertEqual(score, 1)

        # Test elevated
        angles = {'left_shoulder_abduction_angle': 60}
        score = self.assessor._score_reba_upper_arms(angles)
        self.assertEqual(score, 3)

    def test_complete_reba_score(self):
        """Test complete REBA score calculation."""
        angles = {
            'trunk_angle': 30,
            'neck_angle': 20,
            'left_knee_angle': 5,
            'right_knee_angle': 5,
            'left_shoulder_abduction_angle': 60,
            'right_shoulder_abduction_angle': 60,
            'left_elbow_angle': 80,
            'right_elbow_angle': 80,
            'left_wrist_angle': 0,
            'right_wrist_angle': 0
        }

        score = self.assessor.calculate_reba_score(angles)

        self.assertGreaterEqual(score, 1)
        self.assertLessEqual(score, 15)


class TestRAMPAssessor(unittest.TestCase):
    """Test cases for RAMPAssessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {'thresholds': {}}
        self.assessor = RAMPAssessor(self.config)

    def test_neck_assessment(self):
        """Test neck assessment."""
        self.assertEqual(self.assessor._assess_neck(10), 1)  # Acceptable
        self.assertEqual(self.assessor._assess_neck(30), 2)  # Low risk
        self.assertEqual(self.assessor._assess_neck(50), 3)  # Medium risk
        self.assertEqual(self.assessor._assess_neck(70), 4)  # High risk
        self.assertEqual(self.assessor._assess_neck(100), 5)  # Very high

    def test_trunk_assessment(self):
        """Test trunk assessment."""
        self.assertEqual(self.assessor._assess_trunk(10), 1)
        self.assertEqual(self.assessor._assess_trunk(30), 2)
        self.assertEqual(self.assessor._assess_trunk(50), 3)
        self.assertEqual(self.assessor._assess_trunk(70), 4)
        self.assertEqual(self.assessor._assess_trunk(100), 5)

    def test_arm_elevation(self):
        """Test arm elevation assessment."""
        self.assertEqual(self.assessor._assess_arm_elevation(20), 1)
        self.assertEqual(self.assessor._assess_arm_elevation(60), 2)
        self.assertEqual(self.assessor._assess_arm_elevation(100), 3)
        self.assertEqual(self.assessor._assess_arm_elevation(140), 4)
        self.assertEqual(self.assessor._assess_arm_elevation(170), 5)

    def test_elbow_flexion(self):
        """Test elbow flexion assessment."""
        self.assertEqual(self.assessor._assess_elbow_flexion(80), 1)  # Ideal
        self.assertEqual(self.assessor._assess_elbow_flexion(120), 2)  # Low risk
        self.assertEqual(self.assessor._assess_elbow_flexion(150), 3)  # Medium
        self.assertEqual(self.assessor._assess_elbow_flexion(170), 4)  # High
        self.assertEqual(self.assessor._assess_elbow_flexion(30), 5)  # Very high (flexed)

    def test_wrist_posture(self):
        """Test wrist posture assessment."""
        self.assertEqual(self.assessor._assess_wrist_posture(10), 1)
        self.assertEqual(self.assessor._assess_wrist_posture(25), 2)
        self.assertEqual(self.assessor._assess_wrist_posture(40), 3)
        self.assertEqual(self.assessor._assess_wrist_posture(55), 4)
        self.assertEqual(self.assessor._assess_wrist_posture(70), 5)

    def test_complete_ramp_score(self):
        """Test complete RAMP score calculation."""
        angles = {
            'neck_angle': 30,
            'trunk_angle': 40,
            'left_shoulder_abduction_angle': 60,
            'right_shoulder_abduction_angle': 60,
            'left_elbow_angle': 80,
            'right_elbow_angle': 80,
            'left_wrist_angle': 10,
            'right_wrist_angle': 10,
            'left_hip_angle': 30,
            'right_hip_angle': 30,
            'left_knee_angle': 20,
            'right_knee_angle': 20,
            'left_ankle_angle': 10,
            'right_ankle_angle': 10
        }

        result = self.assessor.calculate_ramp_score(angles)

        self.assertIn('ramp_score', result)
        self.assertIn('risk_level', result)
        self.assertGreaterEqual(result['ramp_score'], 1)
        self.assertLessEqual(result['ramp_score'], 5)


class TestErgonomicAnalyzer(unittest.TestCase):
    """Test cases for ErgonomicAnalyzer class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'analysis': {
                'percentile_levels': [50, 75, 90, 95],
                'angle_thresholds': [20, 30, 45, 60],
                'rula_enabled': True,
                'reba_enabled': True,
                'ramp_enabled': True,
                'static_posture': {
                    'velocity_threshold': 5.0,
                    'min_duration': 2.0
                }
            },
            'thresholds': {
                'risk_weights': {
                    'neck': 1.5,
                    'trunk': 1.5
                }
            },
            'output': {
                'generate_recommendations': True
            }
        }
        self.analyzer = ErgonomicAnalyzer(self.config)

        # Create test DataFrame
        np.random.seed(42)
        n_frames = 100
        self.test_df = pd.DataFrame({
            'timestamp': np.linspace(0, 10, n_frames),
            'neck_angle': 20 + 10 * np.sin(np.linspace(0, 4 * np.pi, n_frames)),
            'trunk_angle': 25 + 15 * np.sin(np.linspace(0, 4 * np.pi, n_frames)),
            'left_shoulder_abduction_angle': 30 + 20 * np.random.randn(n_frames),
            'right_shoulder_abduction_angle': 30 + 20 * np.random.randn(n_frames),
            'left_elbow_angle': 80 + 15 * np.random.randn(n_frames),
            'right_elbow_angle': 80 + 15 * np.random.randn(n_frames),
            'left_knee_angle': 10 + 5 * np.random.randn(n_frames),
            'right_knee_angle': 10 + 5 * np.random.randn(n_frames)
        })

    def test_initialization(self):
        """Test analyzer initialization."""
        self.assertIsNotNone(self.analyzer.rula_assessor)
        self.assertIsNotNone(self.analyzer.reba_assessor)
        self.assertIsNotNone(self.analyzer.ramp_assessor)
        self.assertEqual(len(self.analyzer.percentile_levels), 4)

    def test_analyze_angles_data(self):
        """Test complete analysis pipeline."""
        results = self.analyzer.analyze_angles_data(self.test_df)

        # Check main sections
        self.assertIn('metadata', results)
        self.assertIn('posture_classification', results)
        self.assertIn('exposure_analysis', results)
        self.assertIn('movement_analysis', results)
        self.assertIn('risk_summary', results)
        self.assertIn('time_series_stats', results)
        self.assertIn('static_posture_analysis', results)
        self.assertIn('rula_analysis', results)
        self.assertIn('reba_analysis', results)
        self.assertIn('ramp_analysis', results)
        self.assertIn('recommendations', results)
        self.assertIn('overall_risk_score', results)

    def test_posture_classification(self):
        """Test posture classification."""
        classification = self.analyzer.classify_postures(self.test_df)

        self.assertIn('neutral', classification)
        self.assertIn('moderate', classification)
        self.assertIn('high', classification)
        self.assertIn('extreme', classification)

        # Check proportions sum to 1
        total = (classification['neutral']['proportion'] +
                 classification['moderate']['proportion'] +
                 classification['high']['proportion'] +
                 classification['extreme']['proportion'])
        self.assertAlmostEqual(total, 1.0)

    def test_movement_analysis(self):
        """Test movement analysis."""
        movement = self.analyzer.analyze_movement(self.test_df)

        self.assertIn('velocity_stats', movement)
        self.assertIn('frequency_analysis', movement)
        self.assertIn('smoothness_metrics', movement)

    def test_static_posture_detection(self):
        """Test static posture detection."""
        static = self.analyzer.analyze_static_postures(self.test_df)

        self.assertIn('static_periods', static)
        self.assertIn('time_static', static)
        self.assertIn('proportion_static', static)

    def test_risk_summary(self):
        """Test risk summary generation."""
        summary = self.analyzer.generate_risk_summary(self.test_df)

        self.assertIn('overall', summary)
        self.assertIn('neck', summary)
        self.assertIn('trunk', summary)

    def test_time_series_stats(self):
        """Test time series statistics."""
        stats = self.analyzer.calculate_time_series_stats(self.test_df)

        for joint in ['neck', 'trunk']:
            self.assertIn(joint, stats)
            self.assertIn('mean', stats[joint])
            self.assertIn('p95', stats[joint])

    def test_recommendations(self):
        """Test recommendation generation."""
        results = self.analyzer.analyze_angles_data(self.test_df)
        recommendations = results['recommendations']

        self.assertIsInstance(recommendations, list)
        self.assertGreater(len(recommendations), 0)

    def test_overall_risk_score(self):
        """Test overall risk score calculation."""
        results = self.analyzer.analyze_angles_data(self.test_df)

        self.assertIn('overall_risk_score', results)
        self.assertGreaterEqual(results['overall_risk_score'], 0)
        self.assertLessEqual(results['overall_risk_score'], 1)


class TestErgonomicIntegration(unittest.TestCase):
    """Integration tests for ergonomics module."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'analysis': {
                'rula_enabled': True,
                'reba_enabled': True,
                'ramp_enabled': True
            }
        }
        self.analyzer = ErgonomicAnalyzer(self.config)

    def test_end_to_end_with_mock_data(self):
        """Test end-to-end analysis with comprehensive mock data."""
        # Create comprehensive test data with all joints
        n_frames = 200
        t = np.linspace(0, 20, n_frames)

        data = {'timestamp': t}

        # Add all joints
        joints = [
            'neck', 'trunk', 'upper_arms',
            'left_shoulder', 'right_shoulder',
            'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist',
            'left_hip', 'right_hip',
            'left_knee', 'right_knee',
            'left_ankle', 'right_ankle'
        ]

        for joint in joints:
            # Create realistic varying angles
            base_angle = np.random.uniform(20, 40)
            variation = 15 * np.sin(2 * np.pi * 0.2 * t + np.random.uniform(0, 2 * np.pi))
            noise = np.random.normal(0, 2, n_frames)
            data[f'{joint}_angle'] = base_angle + variation + noise

        df = pd.DataFrame(data)

        # Add velocities
        for joint in joints:
            df[f'{joint}_angle_velocity'] = np.gradient(df[f'{joint}_angle'].values, t)

        # Run analysis
        results = self.analyzer.analyze_angles_data(df)

        # Verify all expected sections exist
        expected_sections = [
            'metadata', 'posture_classification', 'exposure_analysis',
            'movement_analysis', 'risk_summary', 'time_series_stats',
            'static_posture_analysis', 'rula_analysis', 'reba_analysis',
            'ramp_analysis', 'recommendations', 'overall_risk_score'
        ]

        for section in expected_sections:
            self.assertIn(section, results, f"Missing section: {section}")

        # Verify joint coverage
        if 'risk_summary' in results:
            for joint in joints:
                self.assertIn(joint, results['risk_summary'],
                              f"Missing joint: {joint}")


if __name__ == '__main__':
    unittest.main()