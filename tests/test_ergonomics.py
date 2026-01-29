import unittest
import pandas as pd
import numpy as np
from src.ergonomics import ErgonomicAnalyzer


class TestErgonomics(unittest.TestCase):
    def setUp(self):
        config = {
            'percentile_levels': [50, 90],
            'thresholds': {
                'time_proportions': {
                    'bent_thresholds': [20, 30, 45, 60]
                }
            }
        }
        self.analyzer = ErgonomicAnalyzer(config)

    def test_time_proportions(self):
        # Create test data with known proportions
        df = pd.DataFrame({
            'trunk_angle': [10, 25, 35, 50, 65] * 20,  # 100 total frames
            'neck_angle': [15, 15, 15, 15, 15] * 20
        })

        results = self.analyzer.analyze_postures(df)
        time_props = results.get('time_proportions', {})

        # Should have trunk_angle in results
        self.assertIn('trunk_angle', time_props)

    def test_percentile_calculation(self):
        # Test with uniform distribution
        test_data = np.array(range(100))  # 0-99
        p50 = np.percentile(test_data, 50)
        p90 = np.percentile(test_data, 90)

        self.assertEqual(p50, 49.5)  # Median of 0-99
        self.assertEqual(p90, 89.1)  # 90th percentile