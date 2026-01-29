import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from .utils import setup_logging
from .constants import RULA_SCORING, REBA_SCORING, ANGLE_THRESHOLDS, RAMP_THRESHOLDS, RAMP_RISK_MATRIX
from scipy import stats

logger = setup_logging()


class RiskAssessor:
    """Base class for ergonomic risk assessment"""

    def __init__(self, config: Dict):
        self.config = config
        self.thresholds = config.get('thresholds', {})

    def classify_posture(self, angles: Dict) -> Dict[str, str]:
        """Classify posture based on angle thresholds"""
        classifications = {}

        for joint, thresholds in ANGLE_THRESHOLDS.items():
            angle_key = f'{joint}_angle'
            if angle_key in angles:
                angle_value = angles[angle_key]

                if angle_value < thresholds['neutral'][1]:
                    classifications[joint] = 'neutral'
                elif angle_value < thresholds['moderate'][1]:
                    classifications[joint] = 'moderate'
                elif angle_value < thresholds['high'][1]:
                    classifications[joint] = 'high'
                else:
                    classifications[joint] = 'extreme'

        return classifications

    def calculate_exposure_index(self, angles_df: pd.DataFrame,
                                 joint: str, threshold: float) -> float:
        """Calculate exposure index for a joint at specific threshold"""
        if f'{joint}_angle' not in angles_df.columns:
            return 0.0

        angles = angles_df[f'{joint}_angle'].dropna().values
        if len(angles) == 0:
            return 0.0

        # Time above threshold
        time_above = np.sum(angles > threshold)
        exposure = time_above / len(angles)

        # Magnitude of exposure (average angle above threshold)
        angles_above = angles[angles > threshold]
        magnitude = np.mean(angles_above) - threshold if len(angles_above) > 0 else 0

        # Combined exposure index
        exposure_index = exposure * magnitude / 10  # Normalized

        return float(exposure_index)


class RULAAssessor(RiskAssessor):
    """Rapid Upper Limb Assessment implementation"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.scoring_tables = RULA_SCORING

    def calculate_rula_score(self, angles: Dict, force_score: int = 1,
                             muscle_use_score: int = 1, load_score: int = 0) -> int:
        """Calculate RULA score for a single posture"""
        # Table A: Upper arm, forearm, wrist scores
        table_a_score = self._calculate_table_a_score(angles)

        # Table B: Neck, trunk, leg scores
        table_b_score = self._calculate_table_b_score(angles)

        # Table C: Combined score from Tables A and B
        combined_score = self._get_combined_score(table_a_score, table_b_score)

        # Apply force and load adjustments
        final_score = combined_score + force_score + muscle_use_score + load_score

        return min(final_score, 7)  # RULA scores range from 1-7

    def _calculate_table_a_score(self, angles: Dict) -> int:
        """Calculate Table A score (Upper arm, forearm, wrist)"""
        score = 1  # Base score

        # Upper arm score
        if 'upper_arms_angle' in angles:
            angle = angles['upper_arms_angle']
            if angle <= 20:
                score += 1
            elif angle <= 45:
                score += 2
            elif angle <= 90:
                score += 3
            else:
                score += 4

        # Arm abduction/adduction
        if 'left_arm_abduction' in angles or 'right_arm_abduction' in angles:
            # Check if arms are abducted
            left_abduction = angles.get('left_arm_abduction', 0)
            right_abduction = angles.get('right_arm_abduction', 0)

            if max(left_abduction, right_abduction) > 45:
                score += 1

        # Wrist score (simplified - would need wrist angles)
        # Assume neutral wrist for now
        score += 1

        return min(score, 6)

    def _calculate_table_b_score(self, angles: Dict) -> int:
        """Calculate Table B score (Neck, trunk, legs)"""
        score = 1  # Base score

        # Neck score
        if 'neck_angle' in angles:
            angle = angles['neck_angle']
            if angle <= 10:
                score += 1
            elif angle <= 20:
                score += 2
            elif angle <= 45:
                score += 3
            else:
                score += 4

        # Trunk score
        if 'trunk_angle' in angles:
            angle = angles['trunk_angle']
            if angle <= 10:
                score += 1
            elif angle <= 20:
                score += 2
            elif angle <= 45:
                score += 3
            elif angle <= 60:
                score += 4
            else:
                score += 5

        # Leg score (simplified)
        score += 1  # Assume standing

        return min(score, 6)

    def _get_combined_score(self, table_a_score: int, table_b_score: int) -> int:
        """Get combined score from Table C"""
        # Simplified Table C
        combined_scores = {
            (1, 1): 1, (1, 2): 2, (1, 3): 3, (1, 4): 3, (1, 5): 4, (1, 6): 5,
            (2, 1): 2, (2, 2): 2, (2, 3): 3, (2, 4): 3, (2, 5): 4, (2, 6): 5,
            (3, 1): 3, (3, 2): 3, (3, 3): 3, (3, 4): 4, (3, 5): 5, (3, 6): 5,
            (4, 1): 4, (4, 2): 4, (4, 3): 4, (4, 4): 5, (4, 5): 6, (4, 6): 6,
            (5, 1): 5, (5, 2): 5, (5, 3): 5, (5, 4): 6, (5, 5): 6, (5, 6): 7,
            (6, 1): 6, (6, 2): 6, (6, 3): 6, (6, 4): 7, (6, 5): 7, (6, 6): 7,
        }

        return combined_scores.get((table_a_score, table_b_score), 3)

    def analyze_time_series(self, angles_df: pd.DataFrame) -> Dict:
        """Analyze RULA scores over time series"""
        if angles_df.empty:
            return {}

        scores = []
        posture_classifications = []

        for _, row in angles_df.iterrows():
            angles_dict = row.to_dict()
            score = self.calculate_rula_score(angles_dict)
            scores.append(score)

            # Classify based on score
            if score <= 3:
                posture_classifications.append('acceptable')
            elif score <= 5:
                posture_classifications.append('investigation_needed')
            else:
                posture_classifications.append('investigation_and_changes_needed')

        scores_array = np.array(scores)

        return {
            'scores': scores_array.tolist(),
            'mean_score': float(np.mean(scores_array)),
            'median_score': float(np.median(scores_array)),
            'max_score': float(np.max(scores_array)),
            'p95_score': float(np.percentile(scores_array, 95)),
            'std_score': float(np.std(scores_array)),
            'time_acceptable': float(np.sum(scores_array <= 3) / len(scores_array)),
            'time_investigation': float(np.sum((scores_array > 3) & (scores_array <= 5)) / len(scores_array)),
            'time_changes_needed': float(np.sum(scores_array > 5) / len(scores_array)),
            'posture_classifications': posture_classifications,
            'score_distribution': self._calculate_score_distribution(scores_array)
        }

    def _calculate_score_distribution(self, scores: np.ndarray) -> Dict:
        """Calculate distribution of RULA scores"""
        score_counts = {}
        for score in range(1, 8):
            count = np.sum(scores == score)
            proportion = count / len(scores)
            score_counts[score] = {
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }
        return score_counts


class REBAAssessor(RiskAssessor):
    """Rapid Entire Body Assessment implementation"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.scoring_tables = REBA_SCORING

    def calculate_reba_score(self, angles: Dict, coupling_score: int = 0,
                             load_score: int = 0, activity_score: int = 0) -> int:
        """Calculate REBA score for a single posture"""
        # Group A: Neck, trunk, legs
        group_a_score = self._calculate_group_a_score(angles)

        # Group B: Upper arms, lower arms, wrists
        group_b_score = self._calculate_group_b_score(angles)

        # Table C: Combined score
        combined_score = self._get_reba_combined_score(group_a_score, group_b_score)

        # Apply adjustments
        final_score = combined_score + coupling_score + load_score + activity_score

        return min(final_score, 12)  # REBA scores range from 1-12

    def _calculate_group_a_score(self, angles: Dict) -> int:
        """Calculate Group A score (Neck, trunk, legs)"""
        score = 0

        # Trunk score
        if 'trunk_angle' in angles:
            angle = angles['trunk_angle']
            if angle <= 5:
                score += 1
            elif angle <= 20:
                score += 2
            elif angle <= 60:
                score += 3
            else:
                score += 4

        # Neck score
        if 'neck_angle' in angles:
            angle = angles['neck_angle']
            if angle <= 5:
                score += 1
            elif angle <= 20:
                score += 2
            else:
                score += 3

        # Leg score (simplified)
        # Assume standing and balanced
        score += 1

        return min(score, 5)

    def _calculate_group_b_score(self, angles: Dict) -> int:
        """Calculate Group B score (Upper arms, lower arms, wrists)"""
        score = 0

        # Upper arm score
        if 'upper_arms_angle' in angles:
            angle = angles['upper_arms_angle']
            if angle <= 20:
                score += 1
            elif angle <= 45:
                score += 2
            elif angle <= 90:
                score += 3
            else:
                score += 4

        # Lower arm score (simplified)
        # Assume between 60-100 degrees
        score += 2

        # Wrist score (simplified)
        # Assume neutral
        score += 1

        return min(score, 5)

    def _get_reba_combined_score(self, group_a_score: int, group_b_score: int) -> int:
        """Get combined score from REBA Table C"""
        # Simplified Table C
        combined_scores = {
            (1, 1): 1, (1, 2): 1, (1, 3): 2, (1, 4): 3, (1, 5): 4,
            (2, 1): 1, (2, 2): 2, (2, 3): 3, (2, 4): 4, (2, 5): 5,
            (3, 1): 2, (3, 2): 3, (3, 3): 4, (3, 4): 5, (3, 5): 6,
            (4, 1): 3, (4, 2): 4, (4, 3): 5, (4, 4): 6, (4, 5): 7,
            (5, 1): 4, (5, 2): 5, (5, 3): 6, (5, 4): 7, (5, 5): 8,
        }

        return combined_scores.get((group_a_score, group_b_score), 3)

    def analyze_time_series(self, angles_df: pd.DataFrame) -> Dict:
        """Analyze REBA scores over time series"""
        if angles_df.empty:
            return {}

        scores = []
        risk_levels = []

        for _, row in angles_df.iterrows():
            angles_dict = row.to_dict()
            score = self.calculate_reba_score(angles_dict)
            scores.append(score)

            # Determine risk level
            if score <= 3:
                risk_levels.append('negligible')
            elif score <= 5:
                risk_levels.append('low')
            elif score <= 7:
                risk_levels.append('medium')
            elif score <= 10:
                risk_levels.append('high')
            else:
                risk_levels.append('very_high')

        scores_array = np.array(scores)

        return {
            'scores': scores_array.tolist(),
            'mean_score': float(np.mean(scores_array)),
            'median_score': float(np.median(scores_array)),
            'max_score': float(np.max(scores_array)),
            'p95_score': float(np.percentile(scores_array, 95)),
            'risk_level_distribution': self._calculate_risk_distribution(risk_levels),
            'action_levels': self._calculate_action_levels(scores_array)
        }

    def _calculate_risk_distribution(self, risk_levels: List[str]) -> Dict:
        """Calculate distribution of risk levels"""
        risk_counts = {}
        total = len(risk_levels)

        for level in ['negligible', 'low', 'medium', 'high', 'very_high']:
            count = risk_levels.count(level)
            proportion = count / total if total > 0 else 0
            risk_counts[level] = {
                'count': count,
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }

        return risk_counts

    def _calculate_action_levels(self, scores: np.ndarray) -> Dict:
        """Calculate REBA action levels"""
        action_levels = {
            'level_0': {'min': 1, 'max': 1, 'action': 'No action required'},
            'level_1': {'min': 2, 'max': 3, 'action': 'Change may be needed'},
            'level_2': {'min': 4, 'max': 7, 'action': 'Further investigation, change soon'},
            'level_3': {'min': 8, 'max': 10, 'action': 'Investigate and implement change'},
            'level_4': {'min': 11, 'max': 12, 'action': 'Implement change now'}
        }

        distribution = {}
        for level, info in action_levels.items():
            count = np.sum((scores >= info['min']) & (scores <= info['max']))
            proportion = count / len(scores)
            distribution[level] = {
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100),
                'action': info['action']
            }

        return distribution


class RAMPAssessor(RiskAssessor):
    """RAMP (Risk Assessment and Management Process) independent assessment"""
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.ramp_thresholds = RAMP_THRESHOLDS
        self.risk_matrix = RAMP_RISK_MATRIX
    
    def calculate_ramp_score(self, angles: Dict, duration_factor: float = 1.0, 
                            frequency_factor: float = 1.0) -> Dict:
        """Calculate RAMP score independent of RULA/REBA"""
        
        # Assess each body part
        neck_score = self._assess_neck(angles.get('neck_angle', 0))
        trunk_score = self._assess_trunk(angles.get('trunk_angle', 0))
        arm_score = self._assess_arms(angles.get('upper_arms_angle', 0))
        
        # Base score (worst of the three)
        base_score = max(neck_score, trunk_score, arm_score)
        
        # Apply duration and frequency modifiers
        duration_modifier = self._get_duration_modifier(duration_factor)
        frequency_modifier = self._get_frequency_modifier(frequency_factor)
        
        # Final RAMP score (1-5 scale)
        final_score = min(base_score + duration_modifier + frequency_modifier, 5)
        
        return {
            'ramp_score': int(final_score),
            'neck_score': neck_score,
            'trunk_score': trunk_score,
            'arm_score': arm_score,
            'duration_modifier': duration_modifier,
            'frequency_modifier': frequency_modifier,
            'risk_level': self._get_risk_level(final_score)
        }
    
    def _assess_neck(self, angle: float) -> int:
        """Assess neck flexion risk (1-5)"""
        thresholds = self.ramp_thresholds['neck_flexion']
        
        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5
    
    def _assess_trunk(self, angle: float) -> int:
        """Assess trunk flexion risk (1-5)"""
        thresholds = self.ramp_thresholds['trunk_flexion']
        
        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5
    
    def _assess_arms(self, angle: float) -> int:
        """Assess arm elevation risk (1-5)"""
        thresholds = self.ramp_thresholds['arm_elevation']
        
        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5
    
    def _get_duration_modifier(self, duration_factor: float) -> int:
        """Get duration modifier (0-2)"""
        thresholds = self.ramp_thresholds['duration_thresholds']
        
        duration_pct = duration_factor * 100
        
        if duration_pct < thresholds['short'][1]:
            return 0
        elif duration_pct < thresholds['moderate'][1]:
            return 1
        else:
            return 2
    
    def _get_frequency_modifier(self, frequency_factor: float) -> int:
        """Get frequency modifier (0-1)"""
        thresholds = self.ramp_thresholds['frequency_thresholds']
        
        if frequency_factor < thresholds['moderate'][0]:
            return 0
        else:
            return 1
    
    def _get_risk_level(self, score: int) -> Dict:
        """Get risk level details from score"""
        for level_key, level_info in self.risk_matrix.items():
            if level_info['score'] == score:
                return {
                    'level': level_key,
                    'name': level_info['name'],
                    'color': level_info['color']
                }
        return {'level': 'level_3', 'name': 'Medium Risk', 'color': 'orange'}
    
    def analyze_time_series(self, angles_df: pd.DataFrame) -> Dict:
        """Analyze RAMP scores over time series"""
        if angles_df.empty:
            return {}
        
        scores = []
        risk_levels = []
        detailed_scores = []
        
        total_frames = len(angles_df)
        
        for idx, row in angles_df.iterrows():
            angles_dict = row.to_dict()
            
            # Calculate duration factor (percentage of time in this posture)
            duration_factor = 1.0 / total_frames
            
            # Calculate frequency (simplified - could be enhanced)
            frequency_factor = 1.0
            
            ramp_result = self.calculate_ramp_score(angles_dict, duration_factor, frequency_factor)
            scores.append(ramp_result['ramp_score'])
            risk_levels.append(ramp_result['risk_level']['name'])
            detailed_scores.append(ramp_result)
        
        scores_array = np.array(scores)
        
        return {
            'scores': scores_array.tolist(),
            'mean_score': float(np.mean(scores_array)),
            'median_score': float(np.median(scores_array)),
            'max_score': int(np.max(scores_array)),
            'p90_score': float(np.percentile(scores_array, 90)),
            'p95_score': float(np.percentile(scores_array, 95)),
            'score_distribution': self._calculate_ramp_distribution(scores_array),
            'risk_level_distribution': self._calculate_risk_level_distribution(risk_levels),
            'time_by_risk_level': self._calculate_time_by_risk(scores_array),
            'detailed_scores': detailed_scores[:100]  # Limit for JSON size
        }
    
    def _calculate_ramp_distribution(self, scores: np.ndarray) -> Dict:
        """Calculate distribution of RAMP scores (1-5)"""
        distribution = {}
        for score in range(1, 6):
            count = np.sum(scores == score)
            proportion = count / len(scores) if len(scores) > 0 else 0
            distribution[f'level_{score}'] = {
                'score': score,
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100),
                'name': self.risk_matrix[f'level_{score}']['name']
            }
        return distribution
    
    def _calculate_risk_level_distribution(self, risk_levels: List[str]) -> Dict:
        """Calculate distribution of risk level names"""
        distribution = {}
        total = len(risk_levels)
        
        for level_name in ['Acceptable', 'Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']:
            count = risk_levels.count(level_name)
            proportion = count / total if total > 0 else 0
            distribution[level_name.lower().replace(' ', '_')] = {
                'count': count,
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }
        
        return distribution
    
    def _calculate_time_by_risk(self, scores: np.ndarray) -> Dict:
        """Calculate time spent in each risk category"""
        total = len(scores)
        
        return {
            'acceptable': float(np.sum(scores == 1) / total),
            'low_risk': float(np.sum(scores == 2) / total),
            'medium_risk': float(np.sum(scores == 3) / total),
            'high_risk': float(np.sum(scores == 4) / total),
            'very_high_risk': float(np.sum(scores == 5) / total),
            'action_required': float(np.sum(scores >= 3) / total),  # Medium or higher
            'urgent_action': float(np.sum(scores >= 4) / total)  # High or very high
        }


class ErgonomicAnalyzer:
    """Complete ergonomic analysis with all scoring systems"""

    def __init__(self, config: Dict):
        self.config = config
        self.rula_assessor = RULAAssessor(config)
        self.reba_assessor = REBAAssessor(config)
        self.ramp_assessor = RAMPAssessor(config)
        self.percentile_levels = config.get('percentile_levels', [50, 90, 95])
        self.time_thresholds = config.get('time_thresholds', [20, 30, 45, 60])

    def analyze_angles_data(self, angles_df: pd.DataFrame) -> Dict:
        """Complete ergonomic analysis of angle data"""
        if angles_df.empty:
            logger.warning("Empty angle data provided")
            return {}

        logger.info(f"Starting ergonomic analysis on {len(angles_df)} data points")

        results = {
            'rula_analysis': self.rula_assessor.analyze_time_series(angles_df),
            'reba_analysis': self.reba_assessor.analyze_time_series(angles_df),
            'ramp_analysis': self.ramp_assessor.analyze_time_series(angles_df),
            'posture_classification': self.classify_postures(angles_df),
            'exposure_analysis': self.calculate_exposure_analysis(angles_df),
            'risk_summary': self.generate_risk_summary(angles_df)
        }

        return results

    def classify_postures(self, angles_df: pd.DataFrame) -> Dict:
        """Classify postures based on angle thresholds"""
        classifications = {
            'neutral': 0,
            'moderate': 0,
            'high': 0,
            'extreme': 0
        }

        total_frames = len(angles_df)

        for _, row in angles_df.iterrows():
            # Get maximum angle across key joints
            max_angle = 0
            for joint in ['neck_angle', 'trunk_angle', 'upper_arms_angle']:
                if joint in row:
                    max_angle = max(max_angle, row[joint])

            # Classify based on maximum angle
            if max_angle < 20:
                classifications['neutral'] += 1
            elif max_angle < 45:
                classifications['moderate'] += 1
            elif max_angle < 60:
                classifications['high'] += 1
            else:
                classifications['extreme'] += 1

        # Convert to proportions
        for key in classifications:
            classifications[key] = {
                'count': classifications[key],
                'proportion': float(classifications[key] / total_frames),
                'percentage': float(classifications[key] / total_frames * 100)
            }

        return classifications

    def calculate_exposure_analysis(self, angles_df: pd.DataFrame) -> Dict:
        """Calculate exposure analysis for key joints"""
        exposure = {}

        key_joints = ['neck', 'trunk', 'upper_arms']

        for joint in key_joints:
            angle_key = f'{joint}_angle'
            if angle_key in angles_df.columns:
                joint_exposure = {}

                # Calculate exposure for each threshold
                for threshold in self.time_thresholds:
                    exposure_index = self.rula_assessor.calculate_exposure_index(
                        angles_df, joint, threshold
                    )
                    joint_exposure[f'>{threshold}deg'] = {
                        'exposure_index': exposure_index,
                        'risk_level': self._classify_exposure_risk(exposure_index)
                    }

                # Calculate cumulative exposure
                angles = angles_df[angle_key].dropna().values
                if len(angles) > 0:
                    # Use scipy.integrate.trapezoid (numpy.trapz deprecated in numpy 2.0+)
                    from scipy.integrate import trapezoid
                    cumulative_exposure = trapezoid(np.maximum(angles - 20, 0)) / len(angles)
                    joint_exposure['cumulative'] = {
                        'value': float(cumulative_exposure),
                        'risk_level': self._classify_exposure_risk(cumulative_exposure / 10)
                    }

                exposure[joint] = joint_exposure

        return exposure

    def _classify_exposure_risk(self, exposure_index: float) -> str:
        """Classify exposure risk level"""
        if exposure_index < 0.1:
            return 'negligible'
        elif exposure_index < 0.3:
            return 'low'
        elif exposure_index < 0.6:
            return 'moderate'
        elif exposure_index < 0.9:
            return 'high'
        else:
            return 'very_high'

    def generate_risk_summary(self, angles_df: pd.DataFrame) -> Dict:
        """Generate comprehensive risk summary"""
        summary = {}

        # Calculate risk metrics for each joint
        key_joints = ['neck', 'trunk', 'upper_arms']

        for joint in key_joints:
            angle_key = f'{joint}_angle'
            velocity_key = f'{joint}_angle_velocity'

            if angle_key in angles_df.columns:
                angles = angles_df[angle_key].dropna().values

                if len(angles) > 0:
                    joint_summary = {
                        'mean_angle': float(np.mean(angles)),
                        'max_angle': float(np.max(angles)),
                        'p95_angle': float(np.percentile(angles, 95)),
                        'time_above_20': float(np.sum(angles > 20) / len(angles)),
                        'time_above_45': float(np.sum(angles > 45) / len(angles)),
                        'angular_range': float(np.max(angles) - np.min(angles))
                    }

                    # Add velocity metrics if available
                    if velocity_key in angles_df.columns:
                        velocities = angles_df[velocity_key].dropna().values
                        abs_velocities = np.abs(velocities)

                        if len(velocities) > 0:
                            joint_summary.update({
                                'mean_velocity': float(np.mean(abs_velocities)),
                                'max_velocity': float(np.max(abs_velocities)),
                                'p95_velocity': float(np.percentile(abs_velocities, 95)),
                                'velocity_variability': float(np.std(abs_velocities))
                            })

                    summary[joint] = joint_summary

        # Overall risk assessment
        summary['overall_risk'] = self._calculate_overall_risk(summary)

        return summary

    def _calculate_overall_risk(self, joint_summaries: Dict) -> Dict:
        """Calculate overall risk score"""
        risk_factors = []

        for joint, summary in joint_summaries.items():
            if isinstance(summary, dict):
                # Angle-based risk
                if 'p95_angle' in summary:
                    angle_risk = min(summary['p95_angle'] / 90, 1.0)
                    risk_factors.append(angle_risk)

                # Time-based risk
                if 'time_above_45' in summary:
                    time_risk = summary['time_above_45']
                    risk_factors.append(time_risk)

        if risk_factors:
            overall_risk = np.mean(risk_factors)

            if overall_risk < 0.2:
                risk_level = 'low'
            elif overall_risk < 0.4:
                risk_level = 'moderate'
            elif overall_risk < 0.6:
                risk_level = 'high'
            else:
                risk_level = 'very_high'
        else:
            overall_risk = 0.0
            risk_level = 'low'

        return {
            'score': float(overall_risk),
            'level': risk_level,
            'factors_considered': len(risk_factors)
        }

    def generate_recommendations(self, analysis_results: Dict) -> List[str]:
        """Generate ergonomic recommendations based on analysis"""
        recommendations = []

        # Check RULA analysis
        if 'rula_analysis' in analysis_results:
            rula = analysis_results['rula_analysis']
            if rula.get('time_changes_needed', 0) > 0.2:
                recommendations.append(
                    "Implement immediate postural adjustments: High RULA scores indicate significant ergonomic risk.")
            if rula.get('mean_score', 0) > 4:
                recommendations.append("Redesign work tasks to reduce sustained awkward postures.")

        # Check REBA analysis
        if 'reba_analysis' in analysis_results:
            reba = analysis_results['reba_analysis']
            if 'risk_level_distribution' in reba:
                if reba['risk_level_distribution'].get('high', {}).get('percentage', 0) > 15:
                    recommendations.append("Provide ergonomic training for high-risk postures identified by REBA.")
                if reba['risk_level_distribution'].get('very_high', {}).get('percentage', 0) > 5:
                    recommendations.append("Urgent intervention required: Very high REBA risk levels detected.")

        # Check posture classification
        if 'posture_classification' in analysis_results:
            posture = analysis_results['posture_classification']
            if posture.get('extreme', {}).get('percentage', 0) > 10:
                recommendations.append("Implement job rotation to reduce time in extreme postures.")
            if posture.get('high', {}).get('percentage', 0) > 30:
                recommendations.append("Provide adjustable workstations to accommodate different postures.")

        # Check exposure analysis
        if 'exposure_analysis' in analysis_results:
            exposure = analysis_results['exposure_analysis']
            for joint, joint_exposure in exposure.items():
                for threshold, data in joint_exposure.items():
                    if isinstance(data, dict) and data.get('risk_level') in ['high', 'very_high']:
                        recommendations.append(
                            f"Reduce {joint} exposure above {threshold.replace('>', '').replace('deg', '')}°: "
                            f"{data.get('risk_level', '').replace('_', ' ').title()} risk level."
                        )

        # Add general recommendations if none specific
        if not recommendations:
            recommendations = [
                "Maintain current work practices with regular posture monitoring.",
                "Consider implementing micro-breaks every 30 minutes.",
                "Ensure proper lighting and workstation setup."
            ]

        return recommendations[:10]  # Limit to top 10 recommendations