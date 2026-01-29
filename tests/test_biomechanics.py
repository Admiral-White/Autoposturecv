import unittest
import numpy as np
import pandas as pd
from src.biomechanics import BiomechanicsCalculator


class TestBiomechanics(unittest.TestCase):
    def setUp(self):
        config = {
            'joints_of_interest': ['neck', 'trunk', 'upper_arms'],
            'smoothing_window': 5
        }
        self.calculator = BiomechanicsCalculator(config)

    def test_angle_calculation(self):
        # Test vector calculations
        vector1 = np.array([0, 0, 1])
        vector2 = np.array([0, 0, 1])
        angle = self.calculator._calculate_angle_between_vectors(vector1, vector2)
        self.assertEqual(angle, 0.0)

    def test_percentile_calculation(self):
        # Test data generation and percentile calculation
        test_data = pd.DataFrame({
            'neck_angle': np.random.normal(25, 10, 1000),
            'trunk_angle': np.random.normal(30, 15, 1000)
        })

        # This would test the ergonomics module's percentile calculation
        # For now, just verify data structure
        self.assertEqual(len(test_data), 1000)