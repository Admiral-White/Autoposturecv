#!/usr/bin/env python3
"""
HIPE Study Research Generator
================================

Generates simulated videos and produces ONLY HIPE research metrics
without RULA, REBA, or RAMP assessments.

Features:
- Pure research-focused analysis
- Arm elevation thresholds (30°, 60°, 90°)
- Trunk flexion thresholds (30°, 45°, 60°, 90°)
- Velocity categories (low/medium/high)
- Neutral recovery metrics
- Action level flags from literature
- No ergonomic scoring (no RULA/REBA/RAMP)
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os
from datetime import datetime
import cv2
from typing import Dict, List, Tuple, Optional

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging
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

logger = setup_logging()


class HIPEResearchGenerator:
    """
    Generate HIPE study research data without ergonomic scoring.
    Pure research metrics only.
    """

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Research-specific colors
        self.colors = {
            'background': (240, 240, 240),
            'floor': (200, 200, 200),
            'person': (50, 100, 200),
            'joint': (0, 0, 255),
            'bone': (0, 255, 0),
            'text': (0, 0, 0),
            'arm_low': (0, 255, 0),  # Green (<30°)
            'arm_moderate': (0, 255, 255),  # Yellow (30-60°)
            'arm_high': (0, 165, 255),  # Orange (60-90°)
            'arm_very_high': (0, 0, 255),  # Red (>90°)
            'trunk_low': (0, 255, 0),  # Green (<30°)
            'trunk_moderate': (0, 255, 255),  # Yellow (30-45°)
            'trunk_high': (0, 165, 255),  # Orange (45-60°)
            'trunk_very_high': (0, 0, 255),  # Red (>60°)
            'action_exceeded': (0, 0, 255),  # Red
            'neutral_zone': (255, 255, 0)  # Cyan
        }

        # Body proportions
        self.body_proportions = {
            'head_radius': 0.08,
            'neck_length': 0.06,
            'torso_length': 0.25,
            'shoulder_width': 0.20,
            'arm_length': 0.25,
            'leg_length': 0.35,
            'hip_width': 0.15
        }

    def generate_hipe_research_video(self, output_path: str, scenario: str, duration: float):
        """
        Generate video with HIPE-only research focus.

        Args:
            output_path: Path to save video
            scenario: Research scenario type
            duration: Video duration in seconds
        """
        total_frames = int(duration * self.fps)

        # Create video writer
        out = cv2.VideoWriter(output_path, self.fourcc, self.fps, (self.width, self.height))

        # Generate research-specific sequence
        if scenario == "arm_elevation":
            sequence = self._generate_arm_elevation_sequence(total_frames)
        elif scenario == "trunk_flexion":
            sequence = self._generate_trunk_flexion_sequence(total_frames)
        elif scenario == "velocity_test":
            sequence = self._generate_velocity_sequence(total_frames)
        elif scenario == "mixed_research":
            sequence = self._generate_mixed_research_sequence(total_frames)
        else:
            sequence = self._generate_default_research_sequence(total_frames)

        # Track research metrics
        research_data = []

        logger.info(f"Generating HIPE research video: {scenario}, {duration}s, {total_frames} frames")

        for frame_idx in range(total_frames):
            posture_params = sequence[frame_idx]

            # Create frame with research overlay
            frame = self._create_research_frame(posture_params, frame_idx, duration)
            out.write(frame)

            # Collect research metrics
            frame_metrics = self._calculate_research_metrics(posture_params, frame_idx, duration)
            research_data.append(frame_metrics)

        out.release()

        # Generate research summary
        research_summary = self._summarize_research_data(research_data, duration)

        # Save research results
        results = {
            'metadata': {
                'generated': datetime.now().isoformat(),
                'scenario': scenario,
                'duration_seconds': duration,
                'total_frames': total_frames,
                'fps': self.fps,
                'research_only': True,
                'no_ergonomic_scoring': True
            },
            'research_metrics': research_summary,
            'frame_data': research_data[:10]  # Sample frames for reference
        }

        results_path = Path(output_path).with_suffix('.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"Research video saved to {output_path}")
        logger.info(f"Research data saved to {results_path}")

        return results

    def _generate_arm_elevation_sequence(self, total_frames: int) -> List[Dict]:
        """Generate sequence focused on arm elevation research."""
        sequence = []

        # Research thresholds: 30°, 60°, 90°
        phases = [
            (0.0, 0.25, 'low', 15),  # Below 30°
            (0.25, 0.5, 'moderate', 45),  # Between 30-60°
            (0.5, 0.75, 'high', 75),  # Between 60-90°
            (0.75, 1.0, 'very_high', 105)  # Above 90°
        ]

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Determine phase
            for start, end, level, angle in phases:
                if start <= progress < end:
                    # Add slight variation
                    variation = 5 * np.sin(2 * np.pi * progress * 2)
                    params = self._get_base_posture()
                    params['left_arm_angle'] = angle + variation
                    params['right_arm_angle'] = angle + variation
                    params['posture_label'] = f"arm_{level}"
                    params['research_focus'] = 'arm_elevation'
                    sequence.append(params)
                    break

        return sequence

    def _generate_trunk_flexion_sequence(self, total_frames: int) -> List[Dict]:
        """Generate sequence focused on trunk flexion research."""
        sequence = []

        # Research thresholds: 30°, 45°, 60°, 90°
        phases = [
            (0.0, 0.2, 'low', 15),  # Below 30°
            (0.2, 0.4, 'moderate', 37),  # 30-45°
            (0.4, 0.6, 'high', 52),  # 45-60°
            (0.6, 0.8, 'very_high', 75),  # 60-90°
            (0.8, 1.0, 'extreme', 100)  # Above 90°
        ]

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            for start, end, level, angle in phases:
                if start <= progress < end:
                    variation = 3 * np.sin(2 * np.pi * progress)
                    params = self._get_base_posture()
                    params['trunk_flexion'] = angle + variation
                    params['posture_label'] = f"trunk_{level}"
                    params['research_focus'] = 'trunk_flexion'
                    sequence.append(params)
                    break

        return sequence

    def _generate_velocity_sequence(self, total_frames: int) -> List[Dict]:
        """Generate sequence focused on velocity research."""
        sequence = []

        # Research velocity thresholds: low (<2.5°/s), high (>45°/s)
        t = np.linspace(0, 2 * np.pi, total_frames)

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames
            params = self._get_base_posture()

            # Create velocity patterns
            if progress < 0.33:
                # Low velocity (slow sine wave)
                angle = 30 + 10 * np.sin(0.5 * t[frame_idx])
                velocity = 5  # Low velocity
            elif progress < 0.66:
                # Medium velocity
                angle = 30 + 20 * np.sin(2 * t[frame_idx])
                velocity = 25  # Medium velocity
            else:
                # High velocity (fast sine wave)
                angle = 30 + 30 * np.sin(5 * t[frame_idx])
                velocity = 60  # High velocity (>45°/s)

            params['left_arm_angle'] = angle
            params['right_arm_angle'] = angle
            params['instantaneous_velocity'] = velocity
            params['posture_label'] = f"vel_{'high' if velocity > 45 else 'med' if velocity > 2.5 else 'low'}"
            params['research_focus'] = 'velocity'
            sequence.append(params)

        return sequence

    def _generate_mixed_research_sequence(self, total_frames: int) -> List[Dict]:
        """Generate mixed research sequence with all metrics."""
        sequence = []

        segments = [
            (0.0, 0.25, 'arm_focus'),
            (0.25, 0.5, 'trunk_focus'),
            (0.5, 0.75, 'velocity_focus'),
            (0.75, 1.0, 'recovery_focus')
        ]

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames
            params = self._get_base_posture()

            for start, end, focus in segments:
                if start <= progress < end:
                    segment_progress = (progress - start) / (end - start)

                    if focus == 'arm_focus':
                        params['left_arm_angle'] = 20 + 80 * segment_progress
                        params['right_arm_angle'] = 20 + 80 * segment_progress
                        params['research_focus'] = 'arm_elevation'

                    elif focus == 'trunk_focus':
                        params['trunk_flexion'] = 10 + 70 * segment_progress
                        params['research_focus'] = 'trunk_flexion'

                    elif focus == 'velocity_focus':
                        freq = 1 + 5 * segment_progress
                        params['left_arm_angle'] = 45 + 20 * np.sin(2 * np.pi * freq * segment_progress)
                        params['right_arm_angle'] = 45 + 20 * np.sin(2 * np.pi * freq * segment_progress)
                        params['research_focus'] = 'velocity'

                    elif focus == 'recovery_focus':
                        # Create neutral recovery periods
                        if segment_progress < 0.3 or segment_progress > 0.7:
                            params['left_arm_angle'] = 15  # Neutral
                            params['right_arm_angle'] = 15
                            params['trunk_flexion'] = 10
                        else:
                            params['left_arm_angle'] = 60
                            params['right_arm_angle'] = 60
                            params['trunk_flexion'] = 40
                        params['research_focus'] = 'recovery'

                    params['posture_label'] = focus
                    break

            sequence.append(params)

        return sequence

    def _generate_default_research_sequence(self, total_frames: int) -> List[Dict]:
        """Generate default research sequence."""
        return self._generate_mixed_research_sequence(total_frames)

    def _get_base_posture(self) -> Dict:
        """Get base posture parameters."""
        return {
            'head_center': np.array([0.5, 0.3]),
            'neck_angle': 5,
            'trunk_angle': 5,
            'trunk_flexion': 5,
            'trunk_lateral': 0,
            'left_arm_angle': 20,
            'right_arm_angle': 20,
            'left_arm_elevation': 0,
            'right_arm_elevation': 0,
            'knee_flexion': 5,
            'posture_label': 'research',
            'research_focus': 'general'
        }

    def _create_research_frame(self, params: Dict, frame_idx: int, duration: float) -> np.ndarray:
        """Create frame with research-focused overlay."""
        frame = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255

        # Draw floor
        floor_y = int(self.height * 0.8)
        cv2.rectangle(frame, (0, floor_y), (self.width, self.height),
                      (200, 200, 200), -1)

        # Calculate joint positions
        joints = self._calculate_joint_positions(params)

        # Draw skeleton with research colors
        self._draw_research_skeleton(frame, joints, params)

        # Draw joints
        self._draw_research_joints(frame, joints, params)

        # Add research overlay
        self._draw_research_overlay(frame, params, frame_idx, duration)

        return frame

    def _draw_research_skeleton(self, frame: np.ndarray, joints: Dict, params: Dict):
        """Draw skeleton with research-based colors."""
        connections = [
            ('head', 'neck'),
            ('neck', 'left_shoulder'),
            ('neck', 'right_shoulder'),
            ('left_shoulder', 'left_elbow'),
            ('left_elbow', 'left_wrist'),
            ('right_shoulder', 'right_elbow'),
            ('right_elbow', 'right_wrist'),
            ('neck', 'hip_center'),
            ('hip_center', 'left_hip'),
            ('hip_center', 'right_hip'),
            ('left_hip', 'left_knee'),
            ('left_knee', 'left_ankle'),
            ('right_hip', 'right_knee'),
            ('right_knee', 'right_ankle')
        ]

        for joint1, joint2 in connections:
            if joint1 in joints and joint2 in joints:
                # Color based on research focus
                if 'arm' in joint1 or 'arm' in joint2:
                    color = self._get_arm_color(params['left_arm_angle'])
                elif 'trunk' in params.get('research_focus', '') or 'hip' in joint1:
                    color = self._get_trunk_color(params['trunk_flexion'])
                else:
                    color = self.colors['bone']

                cv2.line(frame, joints[joint1], joints[joint2], color, 3)

    def _draw_research_joints(self, frame: np.ndarray, joints: Dict, params: Dict):
        """Draw joints with research-based colors."""
        for joint_name, position in joints.items():
            radius = 6 if joint_name in ['head', 'hip_center'] else 4

            if 'shoulder' in joint_name or 'elbow' in joint_name or 'wrist' in joint_name:
                color = self._get_arm_color(params['left_arm_angle'])
            elif 'hip' in joint_name or 'knee' in joint_name or 'ankle' in joint_name:
                color = self._get_trunk_color(params['trunk_flexion'])
            elif 'neck' in joint_name:
                color = self._get_trunk_color(params['neck_angle'])
            else:
                color = (0, 0, 255)

            cv2.circle(frame, position, radius, color, -1)

    def _draw_research_overlay(self, frame: np.ndarray, params: Dict, frame_idx: int, duration: float):
        """Draw research-focused information overlay."""
        y_offset = 180
        x_offset = 20

        # Header
        cv2.putText(frame, "HIPE RESEARCH METRICS ONLY", (x_offset, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(frame, "(No RULA/REBA/RAMP)", (x_offset, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)

        # Research focus
        focus = params.get('research_focus', 'general').replace('_', ' ').title()
        cv2.putText(frame, f"Focus: {focus}", (x_offset, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        # Arm elevation
        arm_color = self._get_arm_color(params['left_arm_angle'])
        cv2.putText(frame, f"Arm Elevation: {params['left_arm_angle']:.1f}°",
                    (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, arm_color, 2)

        # Threshold indicators
        arm_status = self._get_arm_status(params['left_arm_angle'])
        cv2.putText(frame, f"  {arm_status}", (x_offset + 200, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, arm_color, 1)

        # Trunk flexion
        trunk_color = self._get_trunk_color(params['trunk_flexion'])
        cv2.putText(frame, f"Trunk Flexion: {params['trunk_flexion']:.1f}°",
                    (x_offset, y_offset + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, trunk_color, 2)

        trunk_status = self._get_trunk_status(params['trunk_flexion'])
        cv2.putText(frame, f"  {trunk_status}", (x_offset + 200, y_offset + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, trunk_color, 1)

        # Velocity if available
        if 'instantaneous_velocity' in params:
            vel = params['instantaneous_velocity']
            vel_color = self.colors['arm_low'] if vel < 2.5 else self.colors['arm_high'] if vel > 45 else self.colors[
                'arm_moderate']
            cv2.putText(frame, f"Velocity: {vel:.1f}°/s",
                        (x_offset, y_offset + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, vel_color, 2)

        # Action level warnings
        right_x = self.width - 250
        y_action = y_offset

        if params['left_arm_angle'] > 60:
            cv2.putText(frame, "⚠️ ARM >60°", (right_x, y_action),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_action += 25

        if params['trunk_flexion'] > 45:
            cv2.putText(frame, "⚠️ TRUNK >45°", (right_x, y_action),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_action += 25

        # Neutral zone indicator
        if params['left_arm_angle'] < 20 and params['trunk_flexion'] < 20:
            cv2.putText(frame, "✓ NEUTRAL ZONE", (right_x, y_action),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    def _get_arm_color(self, angle: float) -> Tuple[int, int, int]:
        """Get color based on arm elevation threshold."""
        if angle < 30:
            return self.colors['arm_low']
        elif angle < 60:
            return self.colors['arm_moderate']
        elif angle < 90:
            return self.colors['arm_high']
        else:
            return self.colors['arm_very_high']

    def _get_trunk_color(self, angle: float) -> Tuple[int, int, int]:
        """Get color based on trunk flexion threshold."""
        if angle < 30:
            return self.colors['trunk_low']
        elif angle < 45:
            return self.colors['trunk_moderate']
        elif angle < 60:
            return self.colors['trunk_high']
        else:
            return self.colors['trunk_very_high']

    def _get_arm_status(self, angle: float) -> str:
        """Get arm status description."""
        if angle < 30:
            return "Below 30° (Low)"
        elif angle < 60:
            return "30-60° (Moderate)"
        elif angle < 90:
            return "60-90° (High)"
        else:
            return ">90° (Very High)"

    def _get_trunk_status(self, angle: float) -> str:
        """Get trunk status description."""
        if angle < 30:
            return "Below 30° (Low)"
        elif angle < 45:
            return "30-45° (Moderate)"
        elif angle < 60:
            return "45-60° (High)"
        else:
            return ">60° (Very High)"

    def _calculate_joint_positions(self, params: Dict) -> Dict[str, Tuple[int, int]]:
        """Calculate joint positions (simplified for research)."""
        joints = {}

        head_center = (self.width // 2, int(self.height * 0.3))
        joints['head'] = head_center

        neck_base = (head_center[0], head_center[1] + 30)
        joints['neck'] = neck_base

        # Shoulders
        shoulder_width = 80
        left_shoulder = (neck_base[0] - shoulder_width, neck_base[1] + 20)
        right_shoulder = (neck_base[0] + shoulder_width, neck_base[1] + 20)
        joints['left_shoulder'] = left_shoulder
        joints['right_shoulder'] = right_shoulder

        # Elbows (with arm angle)
        arm_length = 100
        arm_rad = np.radians(params['left_arm_angle'])
        left_elbow = (
            left_shoulder[0] - int(arm_length * 0.7 * np.sin(arm_rad)),
            left_shoulder[1] + int(arm_length * 0.7 * np.cos(arm_rad))
        )
        right_elbow = (
            right_shoulder[0] + int(arm_length * 0.7 * np.sin(arm_rad)),
            right_shoulder[1] + int(arm_length * 0.7 * np.cos(arm_rad))
        )
        joints['left_elbow'] = left_elbow
        joints['right_elbow'] = right_elbow

        # Wrists
        left_wrist = (
            left_elbow[0] - int(arm_length * 0.3 * np.sin(arm_rad)),
            left_elbow[1] + int(arm_length * 0.3 * np.cos(arm_rad))
        )
        right_wrist = (
            right_elbow[0] + int(arm_length * 0.3 * np.sin(arm_rad)),
            right_elbow[1] + int(arm_length * 0.3 * np.cos(arm_rad))
        )
        joints['left_wrist'] = left_wrist
        joints['right_wrist'] = right_wrist

        # Hips
        trunk_rad = np.radians(params['trunk_flexion'])
        hip_center = (
            neck_base[0] + int(150 * np.sin(trunk_rad)),
            neck_base[1] + 150
        )
        joints['hip_center'] = hip_center

        hip_width = 60
        left_hip = (hip_center[0] - hip_width, hip_center[1])
        right_hip = (hip_center[0] + hip_width, hip_center[1])
        joints['left_hip'] = left_hip
        joints['right_hip'] = right_hip

        # Knees
        knee_y = hip_center[1] + 100
        left_knee = (left_hip[0], knee_y)
        right_knee = (right_hip[0], knee_y)
        joints['left_knee'] = left_knee
        joints['right_knee'] = right_knee

        # Ankles
        ankle_y = knee_y + 100
        left_ankle = (left_knee[0], ankle_y)
        right_ankle = (right_knee[0], ankle_y)
        joints['left_ankle'] = left_ankle
        joints['right_ankle'] = right_ankle

        return joints

    def _calculate_research_metrics(self, params: Dict, frame_idx: int, duration: float) -> Dict:
        """Calculate research metrics for this frame."""
        time_pct = (frame_idx / self.fps / duration) * 100 if duration > 0 else 0

        return {
            'frame': frame_idx,
            'timestamp': frame_idx / self.fps,
            'arm_elevation': params['left_arm_angle'],
            'trunk_flexion': params['trunk_flexion'],
            'velocity': params.get('instantaneous_velocity', 0),
            'research_focus': params.get('research_focus', 'general'),
            'arm_status': self._get_arm_status(params['left_arm_angle']),
            'trunk_status': self._get_trunk_status(params['trunk_flexion']),
            'arm_30_exceeded': params['left_arm_angle'] > 30,
            'arm_60_exceeded': params['left_arm_angle'] > 60,
            'trunk_45_exceeded': params['trunk_flexion'] > 45,
            'neutral': params['left_arm_angle'] < 20 and params['trunk_flexion'] < 20
        }

    def _summarize_research_data(self, frame_data: List[Dict], duration: float) -> Dict:
        """Summarize research metrics."""
        if not frame_data:
            return {}

        arm_angles = [f['arm_elevation'] for f in frame_data]
        trunk_angles = [f['trunk_flexion'] for f in frame_data]

        # Calculate time above thresholds
        arm_time_30 = sum(1 for a in arm_angles if a > 30) / len(arm_angles) * 100
        arm_time_60 = sum(1 for a in arm_angles if a > 60) / len(arm_angles) * 100
        arm_time_90 = sum(1 for a in arm_angles if a > 90) / len(arm_angles) * 100

        trunk_time_30 = sum(1 for t in trunk_angles if t > 30) / len(trunk_angles) * 100
        trunk_time_45 = sum(1 for t in trunk_angles if t > 45) / len(trunk_angles) * 100
        trunk_time_60 = sum(1 for t in trunk_angles if t > 60) / len(trunk_angles) * 100
        trunk_time_90 = sum(1 for t in trunk_angles if t > 90) / len(trunk_angles) * 100

        # Calculate percentiles
        percentiles = {
            'arm_p10': float(np.percentile(arm_angles, 10)),
            'arm_p50': float(np.percentile(arm_angles, 50)),
            'arm_p90': float(np.percentile(arm_angles, 90)),
            'trunk_p10': float(np.percentile(trunk_angles, 10)),
            'trunk_p50': float(np.percentile(trunk_angles, 50)),
            'trunk_p90': float(np.percentile(trunk_angles, 90))
        }

        # Find neutral recovery periods
        neutral_periods = self._find_neutral_periods(frame_data)

        return {
            'arm_elevation': {
                'thresholds': {
                    '30': float(arm_time_30),
                    '60': float(arm_time_60),
                    '90': float(arm_time_90)
                },
                'percentiles': {
                    'p10': percentiles['arm_p10'],
                    'p50': percentiles['arm_p50'],
                    'p90': percentiles['arm_p90']
                },
                'max': float(np.max(arm_angles)),
                'mean': float(np.mean(arm_angles))
            },
            'trunk_flexion': {
                'thresholds': {
                    '30': float(trunk_time_30),
                    '45': float(trunk_time_45),
                    '60': float(trunk_time_60),
                    '90': float(trunk_time_90)
                },
                'percentiles': percentiles,
                'max': float(np.max(trunk_angles)),
                'mean': float(np.mean(trunk_angles))
            },
            'action_levels': {
                'arm_30_exceeded': arm_time_30 > ACTION_LEVELS['arm_30_exceed'],
                'arm_60_exceeded': arm_time_60 > ACTION_LEVELS['arm_60_exceed'],
                'trunk_45_exceeded': trunk_time_45 > ACTION_LEVELS['trunk_45_exceed']
            },
            'neutral_recovery': neutral_periods,
            'summary': {
                'total_frames': len(frame_data),
                'duration_seconds': duration,
                'research_only': True,
                'no_ergonomic_scoring': True
            }
        }

    def _find_neutral_periods(self, frame_data: List[Dict]) -> Dict:
        """Find neutral recovery periods."""
        neutral_streak = 0
        periods = []

        for frame in frame_data:
            if frame['neutral']:
                neutral_streak += 1
            else:
                if neutral_streak >= 3 * self.fps:  # At least 3 seconds
                    periods.append(neutral_streak / self.fps)
                neutral_streak = 0

        # Check final period
        if neutral_streak >= 3 * self.fps:
            periods.append(neutral_streak / self.fps)

        total_time = sum(periods)
        freq_per_min = len(periods) / (len(frame_data) / self.fps / 60) if frame_data else 0

        return {
            'num_periods': len(periods),
            'total_time_seconds': float(total_time),
            'avg_duration_seconds': float(np.mean(periods)) if periods else 0,
            'frequency_per_minute': float(freq_per_min)
        }


def main():
    parser = argparse.ArgumentParser(
        description='Generate HIPE research videos with pure research metrics (no RULA/REBA/RAMP)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate arm elevation research video
  python scripts/generate_hipe_research.py --scenario arm_elevation --duration 30 --output arm_research.mp4

  # Generate trunk flexion research video
  python scripts/generate_hipe_research.py --scenario trunk_flexion --duration 30 --output trunk_research.mp4

  # Generate velocity research video
  python scripts/generate_hipe_research.py --scenario velocity_test --duration 20 --output velocity_research.mp4

  # Generate mixed research video (all metrics)
  python scripts/generate_hipe_research.py --scenario mixed_research --duration 60 --output mixed_research.mp4

  # Batch generate all research scenarios
  python scripts/generate_hipe_research.py --batch --output research_videos/
        """
    )

    parser.add_argument('--scenario', type=str, default='mixed_research',
                        choices=['arm_elevation', 'trunk_flexion', 'velocity_test', 'mixed_research'],
                        help='Research scenario to generate')
    parser.add_argument('--duration', type=float, default=30.0,
                        help='Video duration in seconds')
    parser.add_argument('--output', type=str, required=True,
                        help='Output file or directory')
    parser.add_argument('--width', type=int, default=1280,
                        help='Video width')
    parser.add_argument('--height', type=int, default=720,
                        help='Video height')
    parser.add_argument('--fps', type=int, default=30,
                        help='Frames per second')
    parser.add_argument('--batch', action='store_true',
                        help='Generate all research scenarios')

    args = parser.parse_args()

    generator = HIPEResearchGenerator(args.width, args.height, args.fps)

    if args.batch:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        scenarios = ['arm_elevation', 'trunk_flexion', 'velocity_test', 'mixed_research']

        for scenario in scenarios:
            output_path = output_dir / f"hipe_{scenario}.mp4"
            print(f"\nGenerating {scenario} research video...")
            generator.generate_hipe_research_video(str(output_path), scenario, args.duration)

        print(f"\n✅ All research videos saved to {output_dir}")

    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        results = generator.generate_hipe_research_video(str(output_path), args.scenario, args.duration)

        # Print research summary
        print("\n" + "=" * 70)
        print("HIPE RESEARCH METRICS SUMMARY")
        print("=" * 70)
        print("(No RULA/REBA/RAMP - Pure Research Only)")
        print("-" * 70)

        metrics = results['research_metrics']

        print("\nARM ELEVATION:")
        print(f"  Time >30°: {metrics['arm_elevation']['thresholds']['30']:.1f}%")
        print(f"  Time >60°: {metrics['arm_elevation']['thresholds']['60']:.1f}%")
        print(f"  Time >90°: {metrics['arm_elevation']['thresholds']['90']:.1f}%")
        print(f"  P90: {metrics['arm_elevation']['percentiles']['p90']:.1f}°")

        print("\nTRUNK FLEXION:")
        print(f"  Time >30°: {metrics['trunk_flexion']['thresholds']['30']:.1f}%")
        print(f"  Time >45°: {metrics['trunk_flexion']['thresholds']['45']:.1f}%")
        print(f"  Time >60°: {metrics['trunk_flexion']['thresholds']['60']:.1f}%")
        print(f"  Time >90°: {metrics['trunk_flexion']['thresholds']['90']:.1f}%")
        print(f"  P90: {metrics['trunk_flexion']['percentiles']['p90']:.1f}°")

        print("\nACTION LEVELS:")
        flags = metrics['action_levels']
        if flags['arm_30_exceeded']:
            print("  ⚠️ Arm >30° EXCEEDS action level (>50% time)")
        if flags['arm_60_exceeded']:
            print("  ⚠️ Arm >60° EXCEEDS action level (>10% time)")
        if flags['trunk_45_exceeded']:
            print("  ⚠️ Trunk >45° EXCEEDS action level (>12.5% time)")
        if not any(flags.values()):
            print("  ✓ All action levels within limits")

        print("\nNEUTRAL RECOVERY:")
        recovery = metrics['neutral_recovery']
        print(f"  Periods: {recovery['num_periods']}")
        print(f"  Frequency: {recovery['frequency_per_minute']:.2f}/min")
        print(f"  Total time: {recovery['total_time_seconds']:.1f}s")

        print("\n" + "=" * 70)
        print(f"Results saved to: {args.output}")
        print("=" * 70)


if __name__ == "__main__":
    main()