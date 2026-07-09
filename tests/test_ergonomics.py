"""
Unit tests for ergonomics module.
Tests RULA, REBA, RAMP assessments and ErgonomicAnalyzer.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added tests for ResearchExposureAnalyzer class
- Added tests for arm elevation threshold calculations
- Added tests for trunk flexion threshold calculations
- Added tests for velocity category distributions
- Added tests for neutral recovery metrics
- Added tests for action level flag checking
- Added tests for P10 percentile support
- Enhanced integration tests with research metrics
- All original functionality preserved unchanged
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
    RAMPAssessor, ErgonomicAnalyzer, ResearchExposureAnalyzer
)
from src.constants import (
    ANGLE_THRESHOLDS, RULA_SCORING, REBA_SCORING, RAMP_THRESHOLDS,
    # NEW: Import research constants
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX,
    TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX,
    VELOCITY_HIGH_MIN,
    VELOCITY_ACTION_MEDIAN,
    ACTION_LEVELS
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


# ======================================================================
# NEW: ResearchExposureAnalyzer tests
# ======================================================================

class TestResearchExposureAnalyzer(unittest.TestCase):
    """Test cases for ResearchExposureAnalyzer class."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {'system': {'fps': 30}}
        self.analyzer = ResearchExposureAnalyzer(self.config)

    def test_initialization(self):
        """Test analyzer initialization."""
        self.assertEqual(self.analyzer.arm_elevation_thresholds, ARM_ELEVATION_THRESHOLDS)
        self.assertEqual(self.analyzer.trunk_flexion_thresholds, TRUNK_FLEXION_THRESHOLDS)
        self.assertEqual(self.analyzer.velocity_low_max, VELOCITY_LOW_MAX)
        self.assertEqual(self.analyzer.velocity_high_min, VELOCITY_HIGH_MIN)

    def test_time_above_thresholds(self):
        """Test time above threshold calculation."""
        # Create test data
        np.random.seed(42)
        angles = pd.Series(np.concatenate([
            np.ones(40) * 20,   # 40% below 30
            np.ones(35) * 45,   # 35% between 30-60
            np.ones(25) * 75    # 25% above 60
        ]))

        results = self.analyzer.calculate_time_above_thresholds(
            angles, [30, 60, 90]
        )

        self.assertAlmostEqual(results[30], 60.0, delta=2.0)  # 35% + 25%
        self.assertAlmostEqual(results[60], 25.0, delta=2.0)  # 25%
        self.assertEqual(results[90], 0.0)

    def test_percentile_calculation(self):
        """Test percentile calculation including P10."""
        np.random.seed(42)
        angles = pd.Series(np.random.normal(45, 15, 1000))

        percentiles = self.analyzer.calculate_angle_percentiles(
            angles, [10, 50, 90]
        )

        self.assertIn(10, percentiles)
        self.assertIn(50, percentiles)
        self.assertIn(90, percentiles)

        # Check order
        self.assertLess(percentiles[10], percentiles[50])
        self.assertLess(percentiles[50], percentiles[90])

    def test_velocity_categories(self):
        """Test velocity category calculation."""
        velocities = pd.Series(np.concatenate([
            np.ones(30) * 1.0,   # 30% low
            np.ones(40) * 20.0,  # 40% medium
            np.ones(30) * 50.0   # 30% high
        ]))

        categories = self.analyzer.calculate_velocity_categories(velocities)

        self.assertAlmostEqual(categories['low'], 30.0, delta=2.0)
        self.assertAlmostEqual(categories['medium'], 40.0, delta=2.0)
        self.assertAlmostEqual(categories['high'], 30.0, delta=2.0)

    def test_neutral_recovery_frequency(self):
        """Test neutral recovery frequency calculation."""
        # 10 seconds at 30 fps
        fps = 30
        neutral_max = 20

        # Pattern: neutral (3s), non-neutral (4s), neutral (3s)
        angles = np.concatenate([
            np.ones(3 * fps) * 15,   # 90 frames neutral
            np.ones(4 * fps) * 45,   # 120 frames non-neutral
            np.ones(3 * fps) * 10    # 90 frames neutral
        ])

        angle_series = pd.Series(angles)

        recovery = self.analyzer.calculate_neutral_recovery_frequency(
            angle_series, neutral_max, min_duration_seconds=2.0, fps=fps
        )

        self.assertEqual(recovery['num_recovery_periods'], 2)
        self.assertAlmostEqual(recovery['total_recovery_time'], 6.0, places=1)

    def test_action_level_checking(self):
        """Test action level flag checking."""
        metrics = {
            'arm_time_above_30': 55.0,   # Exceed ( >50)
            'arm_time_above_60': 5.0,    # OK (<10)
            'arm_median_velocity': 35.0, # Exceed (>30)
            'trunk_time_above_45': 15.0  # Exceed (>12.5)
        }

        flags = self.analyzer.check_action_levels(metrics)

        self.assertTrue(flags['arm_30_exceeded'])
        self.assertFalse(flags['arm_60_exceeded'])
        self.assertTrue(flags['arm_velocity_exceeded'])
        self.assertTrue(flags['trunk_45_exceeded'])

    def test_joint_exposure_analysis(self):
        """Test complete joint exposure analysis."""
        # Create test DataFrame with research-relevant angles
        np.random.seed(42)
        n_frames = 500

        # Mix of arm elevations
        arm_angles = np.concatenate([
            np.random.uniform(10, 25, int(n_frames * 0.4)),  # 40% low
            np.random.uniform(35, 55, int(n_frames * 0.35)), # 35% medium
            np.random.uniform(65, 85, int(n_frames * 0.25))  # 25% high
        ])
        np.random.shuffle(arm_angles)

        # Mix of trunk flexions
        trunk_angles = np.concatenate([
            np.random.uniform(10, 25, int(n_frames * 0.5)),  # 50% low
            np.random.uniform(35, 40, int(n_frames * 0.3)),  # 30% medium
            np.random.uniform(50, 55, int(n_frames * 0.2))   # 20% high
        ])
        np.random.shuffle(trunk_angles)

        df = pd.DataFrame({
            'upper_arms_angle': arm_angles,
            'trunk_angle': trunk_angles
        })

        results = self.analyzer.analyze_joint_exposure(df)

        self.assertIn('arm_elevation', results)
        self.assertIn('trunk_flexion', results)
        self.assertIn('action_level_flags', results)
        self.assertIn('summary', results)

        # Verify arm elevation thresholds (joint name without '_angle' suffix)
        arm_data = results['arm_elevation']['upper_arms']
        self.assertIn(30, arm_data)
        self.assertIn(60, arm_data)
        self.assertIn(90, arm_data)

        # Verify approximate percentages
        self.assertAlmostEqual(arm_data[30], 60.0, delta=5.0)  # 35% + 25%
        self.assertAlmostEqual(arm_data[60], 25.0, delta=5.0)  # 25%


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
                'research_metrics_enabled': True,  # NEW: Enable research metrics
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
        self.assertIsNotNone(self.analyzer.research_analyzer)  # NEW
        self.assertEqual(len(self.analyzer.percentile_levels), 4)

    def test_analyze_angles_data_with_research(self):
        """Test complete analysis pipeline including research metrics."""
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

        # NEW: Check research analysis section
        self.assertIn('research_analysis', results)

        # Check research subsections
        research = results['research_analysis']
        self.assertIn('arm_elevation', research)
        self.assertIn('action_level_flags', research)

        # Check recommendations
        self.assertIn('recommendations', results)
        self.assertIn('overall_risk_score', results)

    def test_research_metrics_in_metadata(self):
        """Test that research metrics are included in metadata."""
        results = self.analyzer.analyze_angles_data(self.test_df)

        self.assertIn('metadata', results)
        self.assertTrue(results['metadata'].get('research_metrics_enabled', False))

        # Check action level flags in metadata
        if 'action_levels_exceeded' in results['metadata']:
            self.assertIsInstance(results['metadata']['action_levels_exceeded'], dict)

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
                'ramp_enabled': True,
                'research_metrics_enabled': True  # NEW: Enable research metrics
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
            'ramp_analysis', 'research_analysis',  # NEW: Research section
            'recommendations', 'overall_risk_score'
        ]

        for section in expected_sections:
            self.assertIn(section, results, f"Missing section: {section}")

        # Verify research section content
        if 'research_analysis' in results:
            research = results['research_analysis']
            self.assertIn('arm_elevation', research)
            self.assertIn('trunk_flexion', research)
            self.assertIn('action_level_flags', research)

        # Verify joint coverage
        if 'risk_summary' in results:
            for joint in joints:
                self.assertIn(joint, results['risk_summary'],
                              f"Missing joint: {joint}")


if __name__ == '__main__':
    unittest.main()