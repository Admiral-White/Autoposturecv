# tests/test_segment_angles.py
# AutoPostureCV - Segment Angle Tests
# Tests for gravity-based segment angle calculations and validation

# Last Updated: 2026-07-09

import pytest
import numpy as np
import pandas as pd
from src.biomechanics import BiomechanicsCalculator


@pytest.fixture
def calculator():
    """Create a BiomechanicsCalculator instance for testing."""
    config = {
        'system': {'fps': 30},
        'biomechanics': {
            'smoothing_window': 5,
            'filter_type': 'savgol',
            'min_visibility': 0.5,
            'calculate_velocity': True
        },
        'analysis': {
            'percentile_levels': [10, 50, 75, 90, 95],
            'angle_thresholds': [20, 30, 45, 60],
            'velocity_thresholds': [10, 20, 30, 45]
        },
        'logging': {'level': 'INFO'}
    }
    return BiomechanicsCalculator(config)


@pytest.fixture
def standing_upright_landmarks():
    """Landmarks for person standing upright with arms at sides."""
    return {
        'hip_center': (0.5, 0.3, 0.0),
        'shoulder_center': (0.5, 0.6, 0.0),
        'left_shoulder': (0.4, 0.6, 0.0),
        'left_elbow': (0.4, 0.4, 0.0),
        'right_shoulder': (0.6, 0.6, 0.0),
        'right_elbow': (0.6, 0.4, 0.0),
        'nose': (0.5, 0.7, 0.0)
    }


@pytest.fixture
def arms_horizontal_landmarks():
    """Landmarks for person with arms horizontal."""
    return {
        'hip_center': (0.5, 0.3, 0.0),
        'shoulder_center': (0.5, 0.6, 0.0),
        'left_shoulder': (0.4, 0.6, 0.0),
        'left_elbow': (0.2, 0.6, 0.0),  # Arm extended horizontally
        'right_shoulder': (0.6, 0.6, 0.0),
        'right_elbow': (0.8, 0.6, 0.0),  # Arm extended horizontally
        'nose': (0.5, 0.7, 0.0)
    }


@pytest.fixture
def bent_forward_landmarks():
    """Landmarks for person bent forward 45 degrees."""
    return {
        'hip_center': (0.5, 0.3, 0.0),
        'shoulder_center': (0.65, 0.5, 0.0),  # Moved forward and down
        'left_shoulder': (0.55, 0.5, 0.0),
        'left_elbow': (0.55, 0.3, 0.0),
        'right_shoulder': (0.75, 0.5, 0.0),
        'right_elbow': (0.75, 0.3, 0.0),
        'nose': (0.7, 0.55, 0.0)
    }


class TestGravityEstimation:
    """Tests for gravity vector estimation."""
    
    def test_estimate_gravity_upright(self, calculator, standing_upright_landmarks):
        """Test gravity estimation for upright posture."""
        gravity = calculator.estimate_gravity_vector(standing_upright_landmarks)
        
        # Gravity should point downward (negative y)
        assert gravity[1] < 0, "Gravity should point downward"
        
        # Should be normalized
        assert np.isclose(np.linalg.norm(gravity), 1.0), "Gravity vector should be normalized"
    
    def test_estimate_gravity_bent_forward(self, calculator, bent_forward_landmarks):
        """Test gravity estimation for bent forward posture."""
        gravity = calculator.estimate_gravity_vector(bent_forward_landmarks)
        
        # Should still be normalized
        assert np.isclose(np.linalg.norm(gravity), 1.0), "Gravity vector should be normalized"
    
    def test_estimate_gravity_missing_landmarks(self, calculator):
        """Test gravity estimation with missing landmarks."""
        landmarks = {'left_shoulder': (0.4, 0.6, 0.0)}
        gravity = calculator.estimate_gravity_vector(landmarks)
        
        # Should return fallback (0, -1, 0)
        assert np.allclose(gravity, [0, -1, 0]), "Should return fallback gravity vector"


class TestArmElevation:
    """Tests for arm elevation angle calculation."""
    
    def test_arms_at_sides(self, calculator, standing_upright_landmarks):
        """Test arm elevation when arms are at sides (should be ~0°)."""
        gravity = calculator.estimate_gravity_vector(standing_upright_landmarks)
        
        left_elevation = calculator.calculate_arm_elevation(
            standing_upright_landmarks['left_shoulder'],
            standing_upright_landmarks['left_elbow'],
            gravity
        )
        
        right_elevation = calculator.calculate_arm_elevation(
            standing_upright_landmarks['right_shoulder'],
            standing_upright_landmarks['right_elbow'],
            gravity
        )
        
        # Arms hanging down should be close to 0°
        assert 0 <= left_elevation <= 15, f"Left arm at sides should be 0-15°, got {left_elevation:.1f}°"
        assert 0 <= right_elevation <= 15, f"Right arm at sides should be 0-15°, got {right_elevation:.1f}°"
    
    def test_arms_horizontal(self, calculator, arms_horizontal_landmarks):
        """Test arm elevation when arms are horizontal (should be ~90°)."""
        gravity = calculator.estimate_gravity_vector(arms_horizontal_landmarks)
        
        left_elevation = calculator.calculate_arm_elevation(
            arms_horizontal_landmarks['left_shoulder'],
            arms_horizontal_landmarks['left_elbow'],
            gravity
        )
        
        right_elevation = calculator.calculate_arm_elevation(
            arms_horizontal_landmarks['right_shoulder'],
            arms_horizontal_landmarks['right_elbow'],
            gravity
        )
        
        # Arms horizontal should be close to 90°
        assert 80 <= left_elevation <= 100, f"Left arm horizontal should be 80-100°, got {left_elevation:.1f}°"
        assert 80 <= right_elevation <= 100, f"Right arm horizontal should be 80-100°, got {right_elevation:.1f}°"
    
    def test_arm_elevation_range(self, calculator):
        """Test that arm elevation stays in valid range (0-180°)."""
        gravity = np.array([0, -1, 0])
        
        # Test various arm positions
        shoulder = (0.5, 0.6, 0.0)
        
        # Arm down
        elbow_down = (0.5, 0.3, 0.0)
        elevation_down = calculator.calculate_arm_elevation(shoulder, elbow_down, gravity)
        assert 0 <= elevation_down <= 180, "Elevation should be in 0-180° range"
        
        # Arm up
        elbow_up = (0.5, 0.9, 0.0)
        elevation_up = calculator.calculate_arm_elevation(shoulder, elbow_up, gravity)
        assert 0 <= elevation_up <= 180, "Elevation should be in 0-180° range"


class TestTrunkInclination:
    """Tests for trunk inclination angle calculation."""
    
    def test_standing_upright(self, calculator, standing_upright_landmarks):
        """Test trunk inclination when standing upright (should be ~0°)."""
        gravity = calculator.estimate_gravity_vector(standing_upright_landmarks)
        
        inclination = calculator.calculate_trunk_inclination(
            standing_upright_landmarks['hip_center'],
            standing_upright_landmarks['shoulder_center'],
            gravity
        )
        
        # Upright should be close to 0°
        assert -10 <= inclination <= 10, f"Upright trunk should be -10 to +10°, got {inclination:.1f}°"
    
    def test_bent_forward(self, calculator, bent_forward_landmarks):
        """Test trunk inclination when bent forward (should be positive)."""
        # Use fixed gravity vector instead of estimating from bent posture
        # (estimating from bent posture gives tilted gravity)
        gravity = np.array([0, -1, 0])  # Fixed downward gravity
        
        inclination = calculator.calculate_trunk_inclination(
            bent_forward_landmarks['hip_center'],
            bent_forward_landmarks['shoulder_center'],
            gravity
        )
        
        # Bent forward should be positive
        assert inclination > 0, f"Forward lean should be positive, got {inclination:.1f}°"
        assert 20 <= inclination <= 60, f"Forward lean should be 20-60°, got {inclination:.1f}°"
    
    def test_trunk_inclination_sign(self, calculator):
        """Test that trunk inclination has correct sign convention."""
        gravity = np.array([0, -1, 0])
        hip = (0.5, 0.3, 0.0)
        
        # Forward lean (positive x)
        shoulder_forward = (0.6, 0.6, 0.0)
        inclination_forward = calculator.calculate_trunk_inclination(hip, shoulder_forward, gravity)
        assert inclination_forward > 0, "Forward lean should be positive"
        
        # Backward lean (negative x)
        shoulder_backward = (0.4, 0.6, 0.0)
        inclination_backward = calculator.calculate_trunk_inclination(hip, shoulder_backward, gravity)
        assert inclination_backward < 0, "Backward lean should be negative"


class TestSegmentAnglesIntegration:
    """Tests for calculate_segment_angles method."""
    
    def test_calculate_all_segment_angles(self, calculator, standing_upright_landmarks):
        """Test calculating all segment angles at once."""
        segment_angles = calculator.calculate_segment_angles(standing_upright_landmarks)
        
        # Should have all expected angles
        assert 'left_arm_elevation' in segment_angles
        assert 'right_arm_elevation' in segment_angles
        assert 'trunk_inclination' in segment_angles
        assert 'neck_inclination' in segment_angles
        
        # All should be valid numbers
        for angle_name, angle_value in segment_angles.items():
            assert isinstance(angle_value, (int, float)), f"{angle_name} should be numeric"
            assert not np.isnan(angle_value), f"{angle_name} should not be NaN"
    
    def test_calculate_all_angles_includes_segments(self, calculator, standing_upright_landmarks):
        """Test that calculate_all_angles includes segment angles."""
        all_angles = calculator.calculate_all_angles(
            standing_upright_landmarks,
            include_segment_angles=True
        )
        
        # Should have both joint and segment angles
        assert 'left_arm_elevation' in all_angles, "Should include segment angles"
        assert 'trunk_inclination' in all_angles, "Should include segment angles"
        
        # Should also have legacy angles
        assert 'trunk' in all_angles or 'neck' in all_angles, "Should include legacy angles"
    
    def test_calculate_all_angles_without_segments(self, calculator, standing_upright_landmarks):
        """Test that segment angles can be excluded."""
        all_angles = calculator.calculate_all_angles(
            standing_upright_landmarks,
            include_segment_angles=False
        )
        
        # Should NOT have segment angles
        assert 'left_arm_elevation' not in all_angles, "Should not include segment angles"
        assert 'trunk_inclination' not in all_angles, "Should not include segment angles"


class TestValidation:
    """Tests for angle validation methods."""
    
    def test_validate_arm_elevation_valid(self, calculator):
        """Test validation of valid arm elevation."""
        validation = calculator.validate_arm_elevation(10.0, 'arms_at_sides')
        
        assert validation['valid'] is True
        assert validation['error'] == 0.0
        assert 'valid' in validation['message'].lower()
    
    def test_validate_arm_elevation_invalid_low(self, calculator):
        """Test validation of arm elevation below expected range."""
        validation = calculator.validate_arm_elevation(-5.0, 'arms_at_sides')
        
        assert validation['valid'] is False
        assert validation['error'] > 0
        assert 'below' in validation['message'].lower()
    
    def test_validate_arm_elevation_invalid_high(self, calculator):
        """Test validation of arm elevation above expected range."""
        validation = calculator.validate_arm_elevation(50.0, 'arms_at_sides')
        
        assert validation['valid'] is False
        assert validation['error'] > 0
        assert 'above' in validation['message'].lower()
    
    def test_validate_trunk_inclination_valid(self, calculator):
        """Test validation of valid trunk inclination."""
        validation = calculator.validate_trunk_inclination(5.0, 'standing_upright')
        
        assert validation['valid'] is True
        assert validation['error'] == 0.0
    
    def test_validate_trunk_inclination_invalid(self, calculator):
        """Test validation of invalid trunk inclination."""
        validation = calculator.validate_trunk_inclination(60.0, 'standing_upright')
        
        assert validation['valid'] is False
        assert validation['error'] > 0


class TestValidationMetrics:
    """Tests for validation metrics calculation."""
    
    def test_calculate_validation_metrics_perfect(self, calculator):
        """Test validation metrics with perfect match."""
        measured = pd.Series([10, 20, 30, 40, 50])
        ground_truth = pd.Series([10, 20, 30, 40, 50])
        
        metrics = calculator.calculate_validation_metrics(measured, ground_truth)
        
        assert metrics['mae'] == 0.0, "MAE should be 0 for perfect match"
        assert metrics['rmse'] == 0.0, "RMSE should be 0 for perfect match"
        assert np.isclose(metrics['correlation'], 1.0), "Correlation should be 1.0 for perfect match"
        assert metrics['bias'] == 0.0, "Bias should be 0 for perfect match"
    
    def test_calculate_validation_metrics_with_error(self, calculator):
        """Test validation metrics with systematic error."""
        measured = pd.Series([15, 25, 35, 45, 55])
        ground_truth = pd.Series([10, 20, 30, 40, 50])
        
        metrics = calculator.calculate_validation_metrics(measured, ground_truth)
        
        assert metrics['mae'] == 5.0, "MAE should be 5.0"
        assert metrics['bias'] == 5.0, "Bias should be 5.0 (systematic overestimation)"
        assert metrics['correlation'] > 0.99, "Correlation should be high"
    
    def test_calculate_validation_metrics_with_nan(self, calculator):
        """Test validation metrics with NaN values."""
        measured = pd.Series([10, np.nan, 30, 40, 50])
        ground_truth = pd.Series([10, 20, np.nan, 40, 50])
        
        metrics = calculator.calculate_validation_metrics(measured, ground_truth)
        
        # Should only use valid samples
        assert metrics['n_samples'] == 3, "Should only count valid samples"
        assert not np.isnan(metrics['mae']), "MAE should not be NaN"
    
    def test_check_validation_targets_met(self, calculator):
        """Test checking if validation targets are met."""
        metrics = {
            'mae': 8.0,
            'correlation': 0.85,
            'bias': 3.0,
            'p50_diff': 10.0,
            'p90_diff': 12.0
        }
        
        targets = calculator.check_validation_targets(metrics, 'arm_elevation')
        
        assert targets['mae_acceptable'] is True, "MAE should be acceptable"
        assert targets['correlation_acceptable'] is True, "Correlation should be acceptable"
        assert targets['bias_acceptable'] is True, "Bias should be acceptable"
        assert targets['percentile_acceptable'] is True, "Percentiles should be acceptable"
        assert targets['all_targets_met'] is True, "All targets should be met"
    
    def test_check_validation_targets_not_met(self, calculator):
        """Test checking when validation targets are not met."""
        metrics = {
            'mae': 15.0,  # Too high
            'correlation': 0.7,  # Too low
            'bias': 8.0,  # Too high
            'p50_diff': 20.0,  # Too high
            'p90_diff': 25.0  # Too high
        }
        
        targets = calculator.check_validation_targets(metrics, 'arm_elevation')
        
        assert targets['mae_acceptable'] is False, "MAE should not be acceptable"
        assert targets['correlation_acceptable'] is False, "Correlation should not be acceptable"
        assert targets['bias_acceptable'] is False, "Bias should not be acceptable"
        assert targets['percentile_acceptable'] is False, "Percentiles should not be acceptable"
        assert targets['all_targets_met'] is False, "Targets should not be met"


class TestCalibration:
    """Tests for calibration with segment angles."""
    
    def test_calibration_with_segment_angles(self, calculator, standing_upright_landmarks):
        """Test that calibration works with segment angles."""
        # Calculate reference angles
        reference_angles = calculator.calculate_all_angles(
            standing_upright_landmarks,
            include_segment_angles=True
        )
        
        # Set calibration
        calculator.set_calibration(reference_angles)
        
        # Calculate calibrated angles (should be close to 0)
        calibrated_angles = calculator.calculate_angles_relative_to_calibration(
            standing_upright_landmarks
        )
        
        # Calibrated angles should be small (close to reference)
        if 'left_arm_elevation' in calibrated_angles:
            assert abs(calibrated_angles['left_arm_elevation']) < 5, \
                "Calibrated angle should be close to 0"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
