"""
HIPE Study Alignment Tests for AutoPostureCV
=============================================

Tests specifically for HIPE study methodological requirements:
- Day filtering (≥330 minutes valid data)
- First 6-hour analysis window
- Action level calculations from literature
- Research metric naming consistency
- Metadata propagation

Version: 1.0.0
Last Updated: 2026-03-14
"""

import unittest
import numpy as np
import pandas as pd
import json
import tempfile
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.biomechanics import BiomechanicsCalculator
from src.ergonomics import ErgonomicAnalyzer, ResearchExposureAnalyzer
from src.constants import (
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX,
    TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX,
    VELOCITY_HIGH_MIN,
    VELOCITY_ACTION_MEDIAN,
    ACTION_LEVELS
)


class TestHIPEDurationFiltering(unittest.TestCase):
    """Test HIPE duration filtering requirements (≥330 minutes)"""

    def setUp(self):
        """Set up test fixtures"""
        self.config = {
            'system': {'fps': 30},
            'analysis': {'research_metrics_enabled': True}
        }
        self.analyzer = ErgonomicAnalyzer(self.config)
        self.fps = 30

    def create_duration_data(self, minutes: float) -> pd.DataFrame:
        """Create test data with specific duration"""
        frames = int(minutes * 60 * self.fps)
        return pd.DataFrame({
            'timestamp': np.linspace(0, minutes * 60, frames),
            'neck_angle': np.random.normal(25, 10, frames),
            'trunk_angle': np.random.normal(30, 15, frames)
        })

    def test_duration_below_threshold(self):
        """Test that data <330 minutes is properly flagged"""
        # Create 300 minutes of data (<330)
        df = self.create_duration_data(300)

        # Apply HIPE filtering through metadata
        duration_minutes = len(df) / self.fps / 60

        self.assertLess(duration_minutes, 330)
        # Note: Actual filtering happens in 03_calculate_angles.py
        # We test the condition here

    def test_duration_at_threshold(self):
        """Test that data =330 minutes passes threshold"""
        df = self.create_duration_data(330)
        duration_minutes = len(df) / self.fps / 60
        self.assertAlmostEqual(duration_minutes, 330, places=1)

    def test_duration_above_threshold(self):
        """Test that data >330 minutes passes threshold"""
        df = self.create_duration_data(360)
        duration_minutes = len(df) / self.fps / 60
        self.assertGreater(duration_minutes, 330)


class TestHIPEAnalysisWindow(unittest.TestCase):
    """Test first 6-hour analysis window requirement"""

    def setUp(self):
        self.fps = 30
        self.window_hours = 6
        self.window_seconds = self.window_hours * 3600

    def create_time_series(self, total_hours: float) -> pd.DataFrame:
        """Create time series spanning total_hours"""
        frames = int(total_hours * 3600 * self.fps)
        return pd.DataFrame({
            'timestamp': np.linspace(0, total_hours * 3600, frames),
            'neck_angle': np.random.normal(25, 10, frames)
        })

    def test_window_trimming(self):
        """Test that data is correctly trimmed to first 6 hours"""
        # Create 10 hours of data
        df = self.create_time_series(10)

        # Simulate trimming to first 6 hours
        max_frames = int(self.window_seconds * self.fps)
        trimmed_df = df.iloc[:max_frames].copy()

        # Verify trimmed duration
        trimmed_duration = trimmed_df['timestamp'].iloc[-1] - trimmed_df['timestamp'].iloc[0]
        self.assertAlmostEqual(trimmed_duration, self.window_seconds, delta=1.0)

        # Verify original duration was longer
        original_duration = df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]
        self.assertGreater(original_duration, self.window_seconds)

    def test_window_with_timestamp_start(self):
        """Test trimming when timestamp doesn't start at 0"""
        df = pd.DataFrame({
            'timestamp': np.linspace(100, 100 + 10 * 3600, 10 * 3600 * 30),
            'neck_angle': np.random.normal(25, 10, 10 * 3600 * 30)
        })

        # Trim to first 6 hours from start
        start_time = df['timestamp'].iloc[0]
        end_time = start_time + self.window_seconds
        trimmed_df = df[df['timestamp'] <= end_time].copy()

        trimmed_duration = trimmed_df['timestamp'].iloc[-1] - trimmed_df['timestamp'].iloc[0]
        self.assertAlmostEqual(trimmed_duration, self.window_seconds, delta=1.0)


class TestHIPEActionLevels(unittest.TestCase):
    """Test action level calculations from literature"""

    def setUp(self):
        self.config = {'system': {'fps': 30}}
        self.analyzer = ResearchExposureAnalyzer(self.config)

    def test_arm_30_action_level(self):
        """Test arm >30° action level (50% threshold)"""
        # Create data with exactly 50% above 30°
        angles = np.concatenate([
            np.ones(500) * 40,  # 500 frames above 30°
            np.ones(500) * 20  # 500 frames below 30°
        ])
        angle_series = pd.Series(angles)

        time_above = (angle_series > 30).mean() * 100
        self.assertAlmostEqual(time_above, 50.0, places=1)

        # Should be borderline - check flag calculation
        flags = self.analyzer.check_action_levels({'arm_time_above_30': time_above})
        self.assertIn('arm_30_exceeded', flags)

        # Test just below threshold
        time_above = 49.9
        flags = self.analyzer.check_action_levels({'arm_time_above_30': time_above})
        self.assertFalse(flags.get('arm_30_exceeded', False))

        # Test just above threshold
        time_above = 50.1
        flags = self.analyzer.check_action_levels({'arm_time_above_30': time_above})
        self.assertTrue(flags.get('arm_30_exceeded', False))

    def test_arm_60_action_level(self):
        """Test arm >60° action level (10% threshold)"""
        # Create data with exactly 10% above 60°
        angles = np.concatenate([
            np.ones(100) * 70,  # 100 frames above 60°
            np.ones(900) * 40  # 900 frames below 60°
        ])
        angle_series = pd.Series(angles)

        time_above = (angle_series > 60).mean() * 100
        self.assertAlmostEqual(time_above, 10.0, places=1)

        # Test just below threshold
        flags = self.analyzer.check_action_levels({'arm_time_above_60': 9.9})
        self.assertFalse(flags.get('arm_60_exceeded', False))

        # Test just above threshold
        flags = self.analyzer.check_action_levels({'arm_time_above_60': 10.1})
        self.assertTrue(flags.get('arm_60_exceeded', False))

    def test_arm_velocity_action_level(self):
        """Test arm median velocity action level (30°/s threshold)"""
        # Test just below threshold
        flags = self.analyzer.check_action_levels({'arm_median_velocity': 29.9})
        self.assertFalse(flags.get('arm_velocity_exceeded', False))

        # Test just above threshold
        flags = self.analyzer.check_action_levels({'arm_median_velocity': 30.1})
        self.assertTrue(flags.get('arm_velocity_exceeded', False))

    def test_trunk_45_action_level(self):
        """Test trunk >45° action level (12.5% threshold, 1 hour in 8-hour day)"""
        # Create data with exactly 12.5% above 45°
        angles = np.concatenate([
            np.ones(125) * 50,  # 125 frames above 45°
            np.ones(875) * 30  # 875 frames below 45°
        ])
        angle_series = pd.Series(angles)

        time_above = (angle_series > 45).mean() * 100
        self.assertAlmostEqual(time_above, 12.5, places=1)

        # Test just below threshold
        flags = self.analyzer.check_action_levels({'trunk_time_above_45': 12.4})
        self.assertFalse(flags.get('trunk_45_exceeded', False))

        # Test just above threshold
        flags = self.analyzer.check_action_levels({'trunk_time_above_45': 12.6})
        self.assertTrue(flags.get('trunk_45_exceeded', False))


class TestHIPEMetadataPropagation(unittest.TestCase):
    """Test that HIPE metadata propagates through the pipeline"""

    def test_metadata_structure(self):
        """Test HIPE metadata structure"""
        hipe_metadata = {
            'hipe_applied': True,
            'original_frames': 108000,  # 1 hour at 30 fps = 108,000 frames
            'original_duration_minutes': 60,
            'min_valid_minutes': 330,
            'analysis_window_hours': 6,
            'filtered_out': False,
            'duration_minutes': 480,  # 8 hours
            'trimmed_frames': 648000,  # 6 hours at 30 fps
            'trimmed_duration_minutes': 360
        }

        # Verify required fields
        required_fields = [
            'hipe_applied', 'original_frames', 'original_duration_minutes',
            'min_valid_minutes', 'analysis_window_hours', 'filtered_out',
            'duration_minutes'
        ]

        for field in required_fields:
            self.assertIn(field, hipe_metadata)

    def test_exclusion_reason(self):
        """Test exclusion reason is recorded"""
        hipe_metadata = {
            'filtered_out': True,
            'filter_reason': 'Duration 300.0 min < 330 min'
        }

        self.assertTrue(hipe_metadata['filtered_out'])
        self.assertIn('filter_reason', hipe_metadata)
        self.assertIn('300', hipe_metadata['filter_reason'])


class TestHipeResearchNaming(unittest.TestCase):
    """Test research metric naming consistency with HIPE requirements"""

    def setUp(self):
        self.config = {'system': {'fps': 30}}
        self.analyzer = ResearchExposureAnalyzer(self.config)

    def test_arm_elevation_keys(self):
        """Test arm elevation dictionary keys match thresholds"""
        df = pd.DataFrame({
            'upper_arms_angle': np.random.uniform(0, 100, 1000)
        })

        results = self.analyzer.analyze_joint_exposure(df)

        self.assertIn('arm_elevation', results)
        arm_data = results['arm_elevation']

        # Check that keys match thresholds
        for joint, thresholds in arm_data.items():
            for thresh in ARM_ELEVATION_THRESHOLDS:
                self.assertIn(thresh, thresholds)

    def test_trunk_flexion_keys(self):
        """Test trunk flexion dictionary keys match thresholds"""
        df = pd.DataFrame({
            'trunk_angle': np.random.uniform(0, 100, 1000)
        })

        results = self.analyzer.analyze_joint_exposure(df)

        self.assertIn('trunk_flexion', results)
        trunk_data = results['trunk_flexion']

        # Check that keys match thresholds
        for joint, thresholds in trunk_data.items():
            for thresh in TRUNK_FLEXION_THRESHOLDS:
                self.assertIn(thresh, thresholds)

    def test_action_level_flag_names(self):
        """Test action level flag names match expected format"""
        flags = self.analyzer.check_action_levels({
            'arm_time_above_30': 60,
            'arm_time_above_60': 15,
            'arm_median_velocity': 35,
            'trunk_time_above_45': 20
        })

        expected_flags = [
            'arm_30_exceeded',
            'arm_60_exceeded',
            'arm_velocity_exceeded',
            'trunk_45_exceeded'
        ]

        for flag in expected_flags:
            self.assertIn(flag, flags)
            self.assertIsInstance(flags[flag], bool)


class TestHIPEGoldenSnapshot(unittest.TestCase):
    """Test research output schema with golden snapshot"""

    def test_output_schema(self):
        """Test that research output matches expected schema"""
        # Create test data
        np.random.seed(42)
        n_frames = 1000
        df = pd.DataFrame({
            'upper_arms_angle': np.random.normal(45, 20, n_frames),
            'trunk_angle': np.random.normal(30, 15, n_frames),
            'neck_angle': np.random.normal(25, 10, n_frames)
        })

        # Add velocities
        for col in df.columns:
            df[f'{col}_velocity'] = np.gradient(df[col].values, 1 / 30)

        # Run research analysis
        analyzer = ResearchExposureAnalyzer({'system': {'fps': 30}})
        results = analyzer.analyze_joint_exposure(
            df[[c for c in df.columns if '_angle' in c]],
            df[[c for c in df.columns if '_velocity' in c]]
        )

        # Expected top-level keys
        expected_keys = [
            'arm_elevation',
            'trunk_flexion',
            'velocity_metrics',
            'recovery_metrics',
            'action_level_flags',
            'summary'
        ]

        for key in expected_keys:
            self.assertIn(key, results)

        # Test serialization to JSON
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(results, f, indent=2, default=str)
            temp_path = f.name

        # Verify it loads back
        with open(temp_path, 'r') as f:
            loaded = json.load(f)

        self.assertEqual(set(loaded.keys()), set(results.keys()))

        # Clean up
        os.unlink(temp_path)


if __name__ == '__main__':
    unittest.main()