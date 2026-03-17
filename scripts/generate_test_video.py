#!/usr/bin/env python3
"""
Generate synthetic test videos for AutoPostureCV
Creates videos with known postures for validation and testing

Version: 2.0.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added HIPE study research-aligned angle thresholds
- Enhanced skeletal overlay with color-coded joints based on risk levels
- Added research metrics display (arm elevation, trunk flexion, velocity)
- Added action level indicators (warning when thresholds exceeded)
- Added neutral posture recovery zones
- Enhanced ground truth with research-aligned metrics
- Added velocity-based color coding for movement speed
- All original functionality preserved
"""

import argparse
import numpy as np
import cv2
from pathlib import Path
import sys
import os
from typing import List, Dict, Tuple, Optional
import json
from datetime import datetime
import random

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging

# ======================================================================
# NEW: Import research constants
# ======================================================================
try:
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

    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    # Define fallback values if constants not available
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    ARM_NEUTRAL_MAX = 20
    TRUNK_NEUTRAL_MAX = 20
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    VELOCITY_ACTION_MEDIAN = 30.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }

logger = setup_logging()


class TestVideoGenerator:
    """Generate synthetic test videos with controlled postures and research-aligned overlays"""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Color definitions - Enhanced with research-aligned colors
        self.colors = {
            'background': (240, 240, 240),
            'floor': (200, 200, 200),
            'person': (50, 100, 200),
            'joint': (0, 0, 255),
            'bone': (0, 255, 0),
            'text': (0, 0, 0),
            # NEW: Research-aligned risk colors
            'low_risk': (0, 255, 0),  # Green
            'moderate_risk': (0, 255, 255),  # Yellow
            'high_risk': (0, 165, 255),  # Orange
            'very_high_risk': (0, 0, 255),  # Red
            'action_level': (0, 0, 255),  # Red for exceeded
            'neutral_zone': (200, 200, 0),  # Cyan for neutral posture
            'velocity_low': (0, 255, 0),  # Green for low velocity
            'velocity_high': (0, 0, 255)  # Red for high velocity
        }

        # Body proportions (normalized to frame height)
        self.body_proportions = {
            'head_radius': 0.08,
            'neck_length': 0.06,
            'torso_length': 0.25,
            'shoulder_width': 0.20,
            'arm_length': 0.25,
            'leg_length': 0.35,
            'hip_width': 0.15
        }

        # NEW: Track previous frame angles for velocity calculation
        self.prev_angles = {}
        self.prev_timestamp = 0

    # ======================================================================
    # NEW: Research-aligned angle color coding
    # ======================================================================

    def _get_arm_risk_color(self, angle: float) -> Tuple[int, int, int]:
        """
        Get color based on arm elevation risk level.

        Args:
            angle: Arm elevation angle in degrees

        Returns:
            BGR color tuple
        """
        if angle < ARM_ELEVATION_THRESHOLDS[0]:  # <30°
            return self.colors['low_risk']
        elif angle < ARM_ELEVATION_THRESHOLDS[1]:  # 30-60°
            return self.colors['moderate_risk']
        elif angle < ARM_ELEVATION_THRESHOLDS[2]:  # 60-90°
            return self.colors['high_risk']
        else:  # >90°
            return self.colors['very_high_risk']

    def _get_trunk_risk_color(self, angle: float) -> Tuple[int, int, int]:
        """
        Get color based on trunk flexion risk level.

        Args:
            angle: Trunk flexion angle in degrees

        Returns:
            BGR color tuple
        """
        if angle < TRUNK_FLEXION_THRESHOLDS[0]:  # <30°
            return self.colors['low_risk']
        elif angle < TRUNK_FLEXION_THRESHOLDS[1]:  # 30-45°
            return self.colors['moderate_risk']
        elif angle < TRUNK_FLEXION_THRESHOLDS[2]:  # 45-60°
            return self.colors['high_risk']
        else:  # >60°
            return self.colors['very_high_risk']

    def _get_velocity_color(self, velocity: float) -> Tuple[int, int, int]:
        """
        Get color based on angular velocity.

        Args:
            velocity: Angular velocity in degrees/second

        Returns:
            BGR color tuple
        """
        abs_vel = abs(velocity)
        if abs_vel < VELOCITY_LOW_MAX:
            return self.colors['velocity_low']
        elif abs_vel < VELOCITY_HIGH_MIN:
            return self.colors['moderate_risk']
        else:
            return self.colors['velocity_high']

    def _calculate_angular_velocity(self, current_angles: Dict, timestamp: float) -> Dict:
        """
        Calculate angular velocity from current and previous frame.

        Args:
            current_angles: Current frame angles
            timestamp: Current timestamp

        Returns:
            Dictionary of angular velocities
        """
        velocities = {}

        if self.prev_angles and timestamp > self.prev_timestamp:
            dt = timestamp - self.prev_timestamp

            for joint, angle in current_angles.items():
                if joint in self.prev_angles:
                    velocity = (angle - self.prev_angles[joint]) / dt
                    velocities[joint] = velocity

        # Update previous frame data
        self.prev_angles = current_angles.copy()
        self.prev_timestamp = timestamp

        return velocities

    def _check_action_levels(self, angles: Dict, frame_idx: int, duration: float) -> Dict:
        """
        Check if current angles exceed action levels.

        Args:
            angles: Current frame angles
            frame_idx: Current frame index
            duration: Total video duration

        Returns:
            Dictionary of exceeded action levels
        """
        exceeded = {}

        # Calculate approximate time percentage (simplified for demo)
        time_pct = (frame_idx / self.fps / duration) * 100 if duration > 0 else 0

        # Check arm >30°
        if 'upper_arms_angle' in angles and time_pct > 0:
            # This is simplified - real check would need cumulative time
            if angles['upper_arms_angle'] > 30:
                exceeded['arm_30'] = angles['upper_arms_angle'] > 30

        # Check arm >60°
        if 'upper_arms_angle' in angles:
            if angles['upper_arms_angle'] > 60:
                exceeded['arm_60'] = angles['upper_arms_angle'] > 60

        # Check trunk >45°
        if 'trunk_flexion' in angles:
            if angles['trunk_flexion'] > 45:
                exceeded['trunk_45'] = angles['trunk_flexion'] > 45

        return exceeded

    def generate_static_posture(self, output_path: str, duration: float,
                                posture_type: str) -> Dict:
        """Generate video with static posture"""
        total_frames = int(duration * self.fps)

        # Create video writer
        out = cv2.VideoWriter(output_path, self.fourcc, self.fps, (self.width, self.height))

        # Calculate posture parameters
        posture_params = self._get_posture_parameters(posture_type)

        # Ground truth angles for validation
        ground_truth = self._calculate_ground_truth(posture_params)

        # Reset velocity tracking
        self.prev_angles = {}
        self.prev_timestamp = 0

        logger.info(f"Generating {posture_type} posture video: {duration}s, {total_frames} frames")

        for frame_idx in range(total_frames):
            # Add slight natural sway to make it realistic
            sway_params = posture_params.copy()
            sway_factor = np.sin(2 * np.pi * frame_idx / self.fps * 0.5) * 2  # 0.5 Hz sway
            sway_params['trunk_angle'] += sway_factor
            sway_params['neck_angle'] += sway_factor * 0.5

            frame = self._create_frame_with_posture(sway_params, frame_idx, duration)
            out.write(frame)

        out.release()

        # Save ground truth with research metrics
        ground_truth['research_metrics'] = self._calculate_research_metrics(ground_truth['angles'])
        ground_truth['metadata']['research_aligned'] = True
        ground_truth['metadata']['thresholds'] = {
            'arm_elevation': ARM_ELEVATION_THRESHOLDS,
            'trunk_flexion': TRUNK_FLEXION_THRESHOLDS,
            'velocity_low': VELOCITY_LOW_MAX,
            'velocity_high': VELOCITY_HIGH_MIN,
            'action_levels': ACTION_LEVELS
        }

        ground_truth_file = Path(output_path).with_suffix('.json')
        with open(ground_truth_file, 'w') as f:
            json.dump(ground_truth, f, indent=2, default=str)

        logger.info(f"Video saved to {output_path}")
        logger.info(f"Ground truth saved to {ground_truth_file}")

        return ground_truth

    def generate_dynamic_sequence(self, output_path: str, duration: float,
                                  sequence_type: str) -> Dict:
        """Generate video with dynamic posture sequence"""
        total_frames = int(duration * self.fps)

        # Create video writer
        out = cv2.VideoWriter(output_path, self.fourcc, self.fps, (self.width, self.height))

        # Define sequence
        if sequence_type == "bending_lifting":
            sequence = self._create_bending_lifting_sequence(total_frames)
        elif sequence_type == "overhead_work":
            sequence = self._create_overhead_work_sequence(total_frames)
        elif sequence_type == "crouching":
            sequence = self._create_crouching_sequence(total_frames)
        else:
            sequence = self._create_mixed_sequence(total_frames)

        ground_truth_frames = []

        # Reset velocity tracking
        self.prev_angles = {}
        self.prev_timestamp = 0

        logger.info(f"Generating {sequence_type} sequence: {duration}s, {total_frames} frames")

        for frame_idx in range(total_frames):
            # Get posture for this frame
            posture_params = sequence[frame_idx]

            # Create frame
            frame = self._create_frame_with_posture(posture_params, frame_idx, duration)
            out.write(frame)

            # Record ground truth with research metrics
            frame_truth = self._calculate_ground_truth(posture_params)
            frame_truth['frame_idx'] = frame_idx
            frame_truth['timestamp'] = frame_idx / self.fps

            # Calculate velocities for this frame
            if frame_idx > 0:
                velocities = self._calculate_angular_velocity(
                    frame_truth['angles'], frame_truth['timestamp']
                )
                frame_truth['velocities'] = velocities

            # Check action levels
            frame_truth['action_levels'] = self._check_action_levels(
                frame_truth['angles'], frame_idx, duration
            )

            ground_truth_frames.append(frame_truth)

        out.release()

        # Save ground truth
        ground_truth = {
            'metadata': {
                'video_file': output_path,
                'sequence_type': sequence_type,
                'duration': duration,
                'total_frames': total_frames,
                'fps': self.fps,
                'generated': datetime.now().isoformat(),
                'research_aligned': True,
                'thresholds': {
                    'arm_elevation': ARM_ELEVATION_THRESHOLDS,
                    'trunk_flexion': TRUNK_FLEXION_THRESHOLDS,
                    'velocity_low': VELOCITY_LOW_MAX,
                    'velocity_high': VELOCITY_HIGH_MIN,
                    'action_levels': ACTION_LEVELS
                }
            },
            'frames': ground_truth_frames,
            'summary': self._calculate_sequence_summary(ground_truth_frames),
            'research_summary': self._calculate_research_summary(ground_truth_frames)
        }

        ground_truth_file = Path(output_path).with_suffix('.json')
        with open(ground_truth_file, 'w') as f:
            json.dump(ground_truth, f, indent=2, default=str)

        logger.info(f"Video saved to {output_path}")
        logger.info(f"Ground truth saved to {ground_truth_file}")

        return ground_truth

    def generate_automotive_repair_task(self, output_path: str, duration: float,
                                        task_type: str) -> Dict:
        """Generate video simulating automotive repair tasks"""
        total_frames = int(duration * self.fps)

        # Create video writer
        out = cv2.VideoWriter(output_path, self.fourcc, self.fps, (self.width, self.height))

        # Define task-specific sequence
        if task_type == "oil_change":
            sequence = self._create_oil_change_sequence(total_frames)
        elif task_type == "brake_repair":
            sequence = self._create_brake_repair_sequence(total_frames)
        elif task_type == "engine_work":
            sequence = self._create_engine_work_sequence(total_frames)
        elif task_type == "tire_change":
            sequence = self._create_tire_change_sequence(total_frames)
        else:
            sequence = self._create_general_repair_sequence(total_frames)

        ground_truth_frames = []

        # Reset velocity tracking
        self.prev_angles = {}
        self.prev_timestamp = 0

        logger.info(f"Generating {task_type} task video: {duration}s, {total_frames} frames")

        for frame_idx in range(total_frames):
            # Get posture for this frame
            posture_params = sequence[frame_idx]

            # Create frame with additional task context
            frame = self._create_repair_frame(posture_params, frame_idx, duration, task_type)
            out.write(frame)

            # Record ground truth
            frame_truth = self._calculate_ground_truth(posture_params)
            frame_truth['frame_idx'] = frame_idx
            frame_truth['timestamp'] = frame_idx / self.fps
            frame_truth['task_phase'] = self._get_task_phase(frame_idx, total_frames, task_type)

            # Calculate velocities for this frame
            if frame_idx > 0:
                velocities = self._calculate_angular_velocity(
                    frame_truth['angles'], frame_truth['timestamp']
                )
                frame_truth['velocities'] = velocities

            # Check action levels
            frame_truth['action_levels'] = self._check_action_levels(
                frame_truth['angles'], frame_idx, duration
            )

            ground_truth_frames.append(frame_truth)

        out.release()

        # Save ground truth
        ground_truth = {
            'metadata': {
                'video_file': output_path,
                'task_type': task_type,
                'duration': duration,
                'total_frames': total_frames,
                'fps': self.fps,
                'generated': datetime.now().isoformat(),
                'research_aligned': True,
                'thresholds': {
                    'arm_elevation': ARM_ELEVATION_THRESHOLDS,
                    'trunk_flexion': TRUNK_FLEXION_THRESHOLDS,
                    'velocity_low': VELOCITY_LOW_MAX,
                    'velocity_high': VELOCITY_HIGH_MIN,
                    'action_levels': ACTION_LEVELS
                }
            },
            'frames': ground_truth_frames,
            'task_analysis': self._analyze_task_postures(ground_truth_frames, task_type),
            'research_summary': self._calculate_research_summary(ground_truth_frames)
        }

        ground_truth_file = Path(output_path).with_suffix('.json')
        with open(ground_truth_file, 'w') as f:
            json.dump(ground_truth, f, indent=2, default=str)

        logger.info(f"Task video saved to {output_path}")
        logger.info(f"Ground truth saved to {ground_truth_file}")

        return ground_truth

    def _get_posture_parameters(self, posture_type: str) -> Dict:
        """Get parameters for specific posture type"""
        # Base parameters (neutral standing)
        params = {
            'head_center': np.array([0.5, 0.3]),  # Normalized coordinates
            'neck_angle': 0,  # Degrees from vertical
            'trunk_angle': 0,  # Degrees from vertical
            'trunk_flexion': 0,  # Forward flexion
            'trunk_lateral': 0,  # Lateral bending
            'left_arm_angle': 20,  # Degrees from torso
            'right_arm_angle': 20,
            'left_arm_elevation': 0,  # Shoulder elevation
            'right_arm_elevation': 0,
            'knee_flexion': 5,  # Slight knee bend
            'posture_label': posture_type
        }

        # Modify based on posture type - using research-aligned thresholds
        if posture_type == "upright":
            params.update({
                'neck_angle': 5,
                'trunk_angle': 5,
                'left_arm_angle': 15,
                'right_arm_angle': 15
            })

        elif posture_type == "forward_bent":
            params.update({
                'trunk_angle': 45,  # At threshold
                'trunk_flexion': 45,
                'neck_angle': 25,
                'left_arm_angle': 60,  # At arm threshold
                'right_arm_angle': 60
            })

        elif posture_type == "deep_bent":
            params.update({
                'trunk_angle': 75,  # Above threshold
                'trunk_flexion': 75,
                'neck_angle': 45,
                'left_arm_angle': 90,  # Above threshold
                'right_arm_angle': 90,
                'knee_flexion': 45
            })

        elif posture_type == "overhead":
            params.update({
                'trunk_angle': 10,
                'left_arm_angle': 120,  # Very high
                'right_arm_angle': 120,
                'left_arm_elevation': 45,
                'right_arm_elevation': 45
            })

        elif posture_type == "crouching":
            params.update({
                'trunk_angle': 30,
                'trunk_flexion': 30,
                'knee_flexion': 90,
                'head_center': np.array([0.5, 0.4])  # Lower due to crouch
            })

        elif posture_type == "twisting":
            params.update({
                'trunk_angle': 20,
                'trunk_lateral': 30,
                'neck_angle': 15,
                'left_arm_angle': 45,
                'right_arm_angle': 80  # Asymmetric for twist
            })

        # Add research-aligned posture types
        elif posture_type == "arm_high":
            params.update({
                'trunk_angle': 10,
                'left_arm_angle': 75,  # Above 60° threshold
                'right_arm_angle': 75
            })

        elif posture_type == "trunk_flexed":
            params.update({
                'trunk_angle': 55,  # Above 45° threshold
                'trunk_flexion': 55,
                'left_arm_angle': 30,
                'right_arm_angle': 30
            })

        return params

    def _create_frame_with_posture(self, posture_params: Dict, frame_idx: int,
                                   duration: float) -> np.ndarray:
        """Create a frame with the specified posture and research-aligned overlay"""
        # Create blank frame
        frame = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255

        # Draw floor
        floor_y = int(self.height * 0.8)
        cv2.rectangle(frame, (0, floor_y), (self.width, self.height),
                      self.colors['floor'], -1)

        # Draw grid for reference (optional)
        self._draw_grid(frame)

        # Calculate body joint positions
        joints = self._calculate_joint_positions(posture_params)

        # Calculate current angles for color coding
        angles = self._calculate_current_angles(posture_params)

        # Draw bones with research-aligned colors
        self._draw_skeleton(frame, joints, angles)

        # Draw joints with risk-based colors
        self._draw_joints(frame, joints, angles)

        # Add posture label
        label = posture_params.get('posture_label', 'Unknown')
        cv2.putText(frame, f"Posture: {label}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, self.colors['text'], 2)

        # Add frame info
        cv2.putText(frame, f"Frame: {frame_idx}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 1)

        # Add research-aligned angle information
        self._draw_research_angle_info(frame, posture_params, frame_idx, duration)

        return frame

    def _create_repair_frame(self, posture_params: Dict, frame_idx: int,
                             duration: float, task_type: str) -> np.ndarray:
        """Create frame with repair task context and research-aligned overlay"""
        # Create base frame with posture
        frame = self._create_frame_with_posture(posture_params, frame_idx, duration)

        # Add task-specific elements
        if task_type == "oil_change":
            # Draw car underside
            car_bottom_y = int(self.height * 0.6)
            cv2.rectangle(frame, (int(self.width * 0.3), car_bottom_y),
                          (int(self.width * 0.7), int(self.height * 0.8)),
                          (100, 100, 100), -1)

            # Draw oil pan
            oil_pan_center = (int(self.width * 0.5), car_bottom_y + 30)
            cv2.circle(frame, oil_pan_center, 30, (0, 0, 150), -1)

            # Draw wrench if arms are extended (high risk)
            if posture_params['right_arm_angle'] > 60:
                wrench_start = self._pixel_coords((0.55, 0.5))
                wrench_end = self._pixel_coords((0.65, 0.45))
                cv2.line(frame, wrench_start, wrench_end, (50, 50, 50), 5)

        elif task_type == "brake_repair":
            # Draw wheel
            wheel_center = (int(self.width * 0.7), int(self.height * 0.6))
            cv2.circle(frame, wheel_center, 80, (50, 50, 50), -1)
            cv2.circle(frame, wheel_center, 60, (100, 100, 100), -1)

            # Draw brake caliper
            caliper_rect = (wheel_center[0] - 40, wheel_center[1] - 20,
                            wheel_center[0] + 40, wheel_center[1] + 20)
            cv2.rectangle(frame, caliper_rect[:2], caliper_rect[2:],
                          (150, 0, 0), -1)

        elif task_type == "engine_work":
            # Draw engine bay
            engine_bay = (int(self.width * 0.4), int(self.height * 0.4),
                          int(self.width * 0.8), int(self.height * 0.7))
            cv2.rectangle(frame, engine_bay[:2], engine_bay[2:],
                          (70, 70, 70), -1)

            # Draw engine components
            cv2.rectangle(frame,
                          (engine_bay[0] + 30, engine_bay[1] + 30),
                          (engine_bay[0] + 100, engine_bay[1] + 100),
                          (100, 100, 150), -1)

        elif task_type == "tire_change":
            # Draw tire on ground
            tire_center = (int(self.width * 0.3), int(self.height * 0.7))
            cv2.circle(frame, tire_center, 60, (80, 80, 80), -1)
            cv2.circle(frame, tire_center, 40, (120, 120, 120), -1)

            # Draw lug nuts
            for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False):
                lug_x = int(tire_center[0] + 45 * np.cos(angle))
                lug_y = int(tire_center[1] + 45 * np.sin(angle))
                cv2.circle(frame, (lug_x, lug_y), 8, (200, 200, 0), -1)

        # Add task label
        cv2.putText(frame, f"Task: {task_type.replace('_', ' ').title()}",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    self.colors['text'], 1)

        # Add task phase if available
        phase = self._get_task_phase(frame_idx, int(duration * self.fps), task_type)
        cv2.putText(frame, f"Phase: {phase}", (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 1)

        return frame

    def _calculate_current_angles(self, params: Dict) -> Dict:
        """Calculate current angles from posture parameters"""
        return {
            'neck_angle': params['neck_angle'],
            'trunk_flexion': params['trunk_flexion'],
            'trunk_angle': params['trunk_angle'],
            'trunk_lateral': params['trunk_lateral'],
            'left_arm_angle': params['left_arm_angle'],
            'right_arm_angle': params['right_arm_angle'],
            'upper_arms_angle': max(params['left_arm_angle'], params['right_arm_angle']),
            'knee_flexion': params['knee_flexion']
        }

    def _draw_skeleton(self, frame: np.ndarray, joints: Dict, angles: Dict):
        """Draw skeleton lines between joints with research-aligned colors"""
        # Define bone connections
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
            ('right_knee', 'right_ankle'),
            ('left_shoulder', 'hip_center'),  # Torso side
            ('right_shoulder', 'hip_center')  # Torso side
        ]

        for joint1, joint2 in connections:
            if joint1 in joints and joint2 in joints:
                # Determine bone color based on relevant angles
                if 'arm' in joint1 or 'arm' in joint2:
                    if 'left' in joint1 or 'left' in joint2:
                        color = self._get_arm_risk_color(angles['left_arm_angle'])
                    else:
                        color = self._get_arm_risk_color(angles['right_arm_angle'])
                elif 'knee' in joint1 or 'knee' in joint2:
                    # Use trunk color for knees (simplified)
                    color = self._get_trunk_risk_color(angles['trunk_flexion'])
                elif 'hip' in joint1 or 'hip' in joint2:
                    color = self._get_trunk_risk_color(angles['trunk_flexion'])
                elif 'neck' in joint1 or 'neck' in joint2:
                    color = self._get_trunk_risk_color(angles['neck_angle'])
                else:
                    color = self.colors['bone']

                cv2.line(frame, joints[joint1], joints[joint2], color, 3)

    def _draw_joints(self, frame: np.ndarray, joints: Dict, angles: Dict):
        """Draw circles at joint positions with risk-based colors"""
        for joint_name, position in joints.items():
            radius = 6 if joint_name in ['head', 'hip_center'] else 4

            # Determine joint color based on risk
            if 'shoulder' in joint_name or 'elbow' in joint_name or 'wrist' in joint_name:
                if 'left' in joint_name:
                    color = self._get_arm_risk_color(angles['left_arm_angle'])
                else:
                    color = self._get_arm_risk_color(angles['right_arm_angle'])
            elif 'hip' in joint_name or 'knee' in joint_name or 'ankle' in joint_name:
                color = self._get_trunk_risk_color(angles['trunk_flexion'])
            elif 'neck' in joint_name:
                color = self._get_trunk_risk_color(angles['neck_angle'])
            else:
                color = self.colors['joint']

            cv2.circle(frame, position, radius, color, -1)

    def _draw_research_angle_info(self, frame: np.ndarray, params: Dict,
                                  frame_idx: int, duration: float):
        """Draw research-aligned angle information on frame"""
        y_offset = 180
        x_offset = 20
        right_x = self.width - 200

        # Calculate time percentage
        time_pct = (frame_idx / self.fps / duration) * 100 if duration > 0 else 0

        # Draw section header
        cv2.putText(frame, "RESEARCH METRICS:", (x_offset, y_offset - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)

        # Neck angle with color coding
        neck_color = self._get_trunk_risk_color(params['neck_angle'])
        cv2.putText(frame, f"Neck: {params['neck_angle']:.0f}°",
                    (x_offset, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    neck_color, 2)

        # Trunk flexion with color coding
        trunk_color = self._get_trunk_risk_color(params['trunk_flexion'])
        cv2.putText(frame, f"Trunk: {params['trunk_flexion']:.0f}°",
                    (x_offset, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    trunk_color, 2)

        # Arm angles with color coding
        left_arm_color = self._get_arm_risk_color(params['left_arm_angle'])
        cv2.putText(frame, f"L Arm: {params['left_arm_angle']:.0f}°",
                    (x_offset, y_offset + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    left_arm_color, 2)

        right_arm_color = self._get_arm_risk_color(params['right_arm_angle'])
        cv2.putText(frame, f"R Arm: {params['right_arm_angle']:.0f}°",
                    (x_offset, y_offset + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    right_arm_color, 2)

        # Draw right side info - Action levels
        cv2.putText(frame, "ACTION LEVELS:", (right_x, y_offset - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)

        # Check arm >30°
        if params['left_arm_angle'] > 30 or params['right_arm_angle'] > 30:
            arm30_color = self.colors['action_level'] if max(params['left_arm_angle'],
                                                             params['right_arm_angle']) > 30 else self.colors['text']
            cv2.putText(frame, f">30°: {max(params['left_arm_angle'], params['right_arm_angle']):.0f}°",
                        (right_x, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        arm30_color, 2)

        # Check arm >60°
        if params['left_arm_angle'] > 60 or params['right_arm_angle'] > 60:
            arm60_color = self.colors['action_level'] if max(params['left_arm_angle'],
                                                             params['right_arm_angle']) > 60 else self.colors['text']
            cv2.putText(frame, f">60°: {max(params['left_arm_angle'], params['right_arm_angle']):.0f}°",
                        (right_x, y_offset + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        arm60_color, 2)

        # Check trunk >45°
        if params['trunk_flexion'] > 45:
            trunk45_color = self.colors['action_level'] if params['trunk_flexion'] > 45 else self.colors['text']
            cv2.putText(frame, f">45°: {params['trunk_flexion']:.0f}°",
                        (right_x, y_offset + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        trunk45_color, 2)

        # Add time percentage
        cv2.putText(frame, f"Time: {time_pct:.1f}%", (right_x, y_offset + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 2)

        # Add neutral zone indicator if applicable
        if (params['left_arm_angle'] < ARM_NEUTRAL_MAX and
                params['right_arm_angle'] < ARM_NEUTRAL_MAX and
                params['trunk_flexion'] < TRUNK_NEUTRAL_MAX):
            cv2.putText(frame, "✓ NEUTRAL ZONE", (right_x, y_offset + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['low_risk'], 2)

        # Draw threshold legend
        legend_y = self.height - 100
        cv2.putText(frame, "Risk Levels:", (20, legend_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)

        # Low risk
        cv2.putText(frame, "● Low (<30°)", (20, legend_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['low_risk'], 1)

        # Moderate risk
        cv2.putText(frame, "● Moderate (30-60°)", (20, legend_y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['moderate_risk'], 1)

        # High risk
        cv2.putText(frame, "● High (60-90°)", (20, legend_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['high_risk'], 1)

        # Very high risk
        cv2.putText(frame, "● Very High (>90°)", (20, legend_y + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors['very_high_risk'], 1)

    def _draw_grid(self, frame: np.ndarray):
        """Draw reference grid"""
        grid_size = 50

        # Vertical lines
        for x in range(0, self.width, grid_size):
            cv2.line(frame, (x, 0), (x, self.height), (220, 220, 220), 1)

        # Horizontal lines
        for y in range(0, self.height, grid_size):
            cv2.line(frame, (0, y), (self.width, y), (220, 220, 220), 1)

    def _pixel_coords(self, normalized_coords: Tuple[float, float]) -> Tuple[int, int]:
        """Convert normalized coordinates (0-1) to pixel coordinates"""
        x_norm, y_norm = normalized_coords
        x = int(x_norm * self.width)
        y = int(y_norm * self.height)
        return (x, y)

    def _calculate_joint_positions(self, params: Dict) -> Dict[str, Tuple[int, int]]:
        """Calculate pixel coordinates for all joints (unchanged from original)"""
        joints = {}

        # Convert normalized coordinates to pixels
        head_center = self._pixel_coords(params['head_center'])

        # Calculate body dimensions
        head_radius = int(self.height * self.body_proportions['head_radius'])
        neck_length = int(self.height * self.body_proportions['neck_length'])
        torso_length = int(self.height * self.body_proportions['torso_length'])
        shoulder_width = int(self.height * self.body_proportions['shoulder_width'])
        arm_length = int(self.height * self.body_proportions['arm_length'])
        leg_length = int(self.height * self.body_proportions['leg_length'])
        hip_width = int(self.height * self.body_proportions['hip_width'])

        # Head (simplified as circle)
        joints['head'] = head_center

        # Neck base (below head)
        neck_angle_rad = np.radians(params['neck_angle'])
        neck_base = (
            head_center[0] + int(neck_length * np.sin(neck_angle_rad)),
            head_center[1] + int(neck_length * np.cos(neck_angle_rad))
        )
        joints['neck'] = neck_base

        # Shoulders
        trunk_angle_rad = np.radians(params['trunk_angle'])
        trunk_lateral_rad = np.radians(params['trunk_lateral'])

        left_shoulder = (
            neck_base[0] - int(shoulder_width / 2 * np.cos(trunk_lateral_rad)),
            neck_base[1] + int(shoulder_width / 2 * np.sin(trunk_lateral_rad))
        )
        right_shoulder = (
            neck_base[0] + int(shoulder_width / 2 * np.cos(trunk_lateral_rad)),
            neck_base[1] - int(shoulder_width / 2 * np.sin(trunk_lateral_rad))
        )
        joints['left_shoulder'] = left_shoulder
        joints['right_shoulder'] = right_shoulder

        # Torso/hip center
        hip_center = (
            neck_base[0] + int(torso_length * np.sin(trunk_angle_rad + trunk_lateral_rad)),
            neck_base[1] + int(torso_length * np.cos(trunk_angle_rad))
        )
        joints['hip_center'] = hip_center

        # Hips
        left_hip = (
            hip_center[0] - int(hip_width / 2),
            hip_center[1]
        )
        right_hip = (
            hip_center[0] + int(hip_width / 2),
            hip_center[1]
        )
        joints['left_hip'] = left_hip
        joints['right_hip'] = right_hip

        # Elbows
        left_arm_angle_rad = np.radians(params['left_arm_angle'])
        left_elbow = (
            left_shoulder[0] + int(arm_length / 2 * np.sin(left_arm_angle_rad)),
            left_shoulder[1] + int(arm_length / 2 * np.cos(left_arm_angle_rad))
        )

        right_arm_angle_rad = np.radians(params['right_arm_angle'])
        right_elbow = (
            right_shoulder[0] + int(arm_length / 2 * np.sin(right_arm_angle_rad)),
            right_shoulder[1] + int(arm_length / 2 * np.cos(right_arm_angle_rad))
        )
        joints['left_elbow'] = left_elbow
        joints['right_elbow'] = right_elbow

        # Wrists (simplified - extended from elbows)
        left_wrist = (
            left_elbow[0] + int(arm_length / 2 * np.sin(left_arm_angle_rad)),
            left_elbow[1] + int(arm_length / 2 * np.cos(left_arm_angle_rad))
        )
        right_wrist = (
            right_elbow[0] + int(arm_length / 2 * np.sin(right_arm_angle_rad)),
            right_elbow[1] + int(arm_length / 2 * np.cos(right_arm_angle_rad))
        )
        joints['left_wrist'] = left_wrist
        joints['right_wrist'] = right_wrist

        # Knees
        knee_flexion_rad = np.radians(params['knee_flexion'])
        left_knee = (
            left_hip[0],
            left_hip[1] + int(leg_length / 2 * np.cos(knee_flexion_rad))
        )
        right_knee = (
            right_hip[0],
            right_hip[1] + int(leg_length / 2 * np.cos(knee_flexion_rad))
        )
        joints['left_knee'] = left_knee
        joints['right_knee'] = right_knee

        # Ankles
        left_ankle = (
            left_knee[0],
            left_knee[1] + int(leg_length / 2 * np.cos(knee_flexion_rad))
        )
        right_ankle = (
            right_knee[0],
            right_knee[1] + int(leg_length / 2 * np.cos(knee_flexion_rad))
        )
        joints['left_ankle'] = left_ankle
        joints['right_ankle'] = right_ankle

        return joints

    def _calculate_ground_truth(self, params: Dict) -> Dict:
        """Calculate ground truth angles from posture parameters"""
        return {
            'posture_label': params['posture_label'],
            'angles': {
                'neck_angle': float(params['neck_angle']),
                'trunk_flexion': float(params['trunk_flexion']),
                'trunk_angle': float(params['trunk_angle']),
                'trunk_lateral': float(params['trunk_lateral']),
                'left_arm_angle': float(params['left_arm_angle']),
                'right_arm_angle': float(params['right_arm_angle']),
                'upper_arms_angle': float(max(params['left_arm_angle'],
                                              params['right_arm_angle'])),
                'knee_flexion': float(params['knee_flexion'])
            },
            'joint_positions': self._get_joint_coordinates(params)
        }

    def _get_joint_coordinates(self, params: Dict) -> Dict:
        """Get normalized joint coordinates"""
        joints = self._calculate_joint_positions(params)

        # Convert to normalized coordinates
        normalized = {}
        for joint_name, (x, y) in joints.items():
            normalized[joint_name] = {
                'x': float(x / self.width),
                'y': float(y / self.height)
            }

        return normalized

    # ======================================================================
    # NEW: Research metrics calculation
    # ======================================================================

    def _calculate_research_metrics(self, angles: Dict) -> Dict:
        """Calculate research-aligned metrics from angles"""
        return {
            'arm_elevation': {
                'left': angles.get('left_arm_angle', 0),
                'right': angles.get('right_arm_angle', 0),
                'max': max(angles.get('left_arm_angle', 0),
                           angles.get('right_arm_angle', 0))
            },
            'trunk_flexion': angles.get('trunk_flexion', 0),
            'neck_angle': angles.get('neck_angle', 0),
            'threshold_status': {
                'arm_30_exceeded': max(angles.get('left_arm_angle', 0),
                                       angles.get('right_arm_angle', 0)) > 30,
                'arm_60_exceeded': max(angles.get('left_arm_angle', 0),
                                       angles.get('right_arm_angle', 0)) > 60,
                'trunk_45_exceeded': angles.get('trunk_flexion', 0) > 45
            }
        }

    def _calculate_research_summary(self, frames: List[Dict]) -> Dict:
        """Calculate research-aligned summary statistics"""
        if not frames:
            return {}

        # Extract angles
        arm_angles = []
        trunk_angles = []
        neck_angles = []

        for frame in frames:
            arm_angles.append(frame['angles']['upper_arms_angle'])
            trunk_angles.append(frame['angles']['trunk_flexion'])
            neck_angles.append(frame['angles']['neck_angle'])

        arm_array = np.array(arm_angles)
        trunk_array = np.array(trunk_angles)
        neck_array = np.array(neck_angles)

        # Calculate time above thresholds
        arm_time_30 = np.sum(arm_array > 30) / len(arm_array) * 100
        arm_time_60 = np.sum(arm_array > 60) / len(arm_array) * 100
        trunk_time_45 = np.sum(trunk_array > 45) / len(trunk_array) * 100

        # Calculate percentiles
        percentiles = [10, 50, 90, 95]

        return {
            'arm_elevation': {
                'p10': float(np.percentile(arm_array, 10)),
                'p50': float(np.percentile(arm_array, 50)),
                'p90': float(np.percentile(arm_array, 90)),
                'p95': float(np.percentile(arm_array, 95)),
                'time_above_30': float(arm_time_30),
                'time_above_60': float(arm_time_60)
            },
            'trunk_flexion': {
                'p10': float(np.percentile(trunk_array, 10)),
                'p50': float(np.percentile(trunk_array, 50)),
                'p90': float(np.percentile(trunk_array, 90)),
                'p95': float(np.percentile(trunk_array, 95)),
                'time_above_45': float(trunk_time_45)
            },
            'neck_angle': {
                'p10': float(np.percentile(neck_array, 10)),
                'p50': float(np.percentile(neck_array, 50)),
                'p90': float(np.percentile(neck_array, 90)),
                'p95': float(np.percentile(neck_array, 95))
            },
            'action_levels_exceeded': {
                'arm_30': arm_time_30 > ACTION_LEVELS['arm_30_exceed'],
                'arm_60': arm_time_60 > ACTION_LEVELS['arm_60_exceed'],
                'trunk_45': trunk_time_45 > ACTION_LEVELS['trunk_45_exceed']
            }
        }

    # ======================================================================
    # Sequence generation methods (unchanged from original)
    # ======================================================================

    def _create_bending_lifting_sequence(self, total_frames: int) -> List[Dict]:
        """Create bending and lifting sequence"""
        sequence = []

        # Define keyframes
        keyframes = [
            (0.0, 'upright'),  # Start upright
            (0.2, 'forward_bent'),  # Bend forward
            (0.4, 'deep_bent'),  # Deep bend
            (0.5, 'deep_bent'),  # Hold at bottom
            (0.6, 'forward_bent'),  # Start lifting
            (0.8, 'upright'),  # Return upright
            (1.0, 'upright')  # End upright
        ]

        # Generate smooth transitions between keyframes
        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Find current segment
            for i in range(len(keyframes) - 1):
                if keyframes[i][0] <= progress < keyframes[i + 1][0]:
                    start_progress, start_posture = keyframes[i]
                    end_progress, end_posture = keyframes[i + 1]

                    # Calculate interpolation factor
                    segment_length = end_progress - start_progress
                    if segment_length > 0:
                        t = (progress - start_progress) / segment_length
                    else:
                        t = 0

                    # Get posture parameters
                    start_params = self._get_posture_parameters(start_posture)
                    end_params = self._get_posture_parameters(end_posture)

                    # Interpolate
                    interpolated = self._interpolate_postures(start_params, end_params, t)
                    sequence.append(interpolated)
                    break
            else:
                # Use last keyframe
                sequence.append(self._get_posture_parameters(keyframes[-1][1]))

        return sequence

    def _create_overhead_work_sequence(self, total_frames: int) -> List[Dict]:
        """Create overhead work sequence"""
        sequence = []

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Create cyclic overhead motion
            angle_variation = 30 * np.sin(2 * np.pi * progress * 2)  # 2 cycles

            params = self._get_posture_parameters('overhead')
            params['left_arm_angle'] = 120 + angle_variation
            params['right_arm_angle'] = 120 + angle_variation

            # Add slight trunk movement
            params['trunk_angle'] = 10 + 5 * np.sin(2 * np.pi * progress)

            sequence.append(params)

        return sequence

    def _create_crouching_sequence(self, total_frames: int) -> List[Dict]:
        """Create crouching sequence"""
        sequence = []

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Create crouch-stand cycle
            crouch_factor = (np.sin(2 * np.pi * progress) + 1) / 2  # 0 to 1

            # Start from upright
            params = self._get_posture_parameters('upright')

            # Interpolate to crouching
            crouch_params = self._get_posture_parameters('crouching')

            params['trunk_angle'] = self._interpolate_value(
                params['trunk_angle'], crouch_params['trunk_angle'], crouch_factor
            )
            params['trunk_flexion'] = self._interpolate_value(
                params['trunk_flexion'], crouch_params['trunk_flexion'], crouch_factor
            )
            params['knee_flexion'] = self._interpolate_value(
                params['knee_flexion'], crouch_params['knee_flexion'], crouch_factor
            )

            # Lower head during crouch
            params['head_center'] = np.array([0.5, 0.3 + 0.1 * crouch_factor])

            sequence.append(params)

        return sequence

    def _create_mixed_sequence(self, total_frames: int) -> List[Dict]:
        """Create mixed posture sequence"""
        sequence = []

        # Define posture changes
        posture_durations = [
            (0.2, 'upright'),
            (0.35, 'forward_bent'),
            (0.5, 'deep_bent'),
            (0.65, 'twisting'),
            (0.8, 'crouching'),
            (1.0, 'upright')
        ]

        current_frame = 0

        for i in range(len(posture_durations) - 1):
            start_progress, start_posture = posture_durations[i]
            end_progress, end_posture = posture_durations[i + 1]

            start_frame = int(start_progress * total_frames)
            end_frame = int(end_progress * total_frames)
            segment_frames = end_frame - start_frame

            start_params = self._get_posture_parameters(start_posture)
            end_params = self._get_posture_parameters(end_posture)

            for j in range(segment_frames):
                t = j / segment_frames if segment_frames > 0 else 0
                interpolated = self._interpolate_postures(start_params, end_params, t)
                sequence.append(interpolated)

        # Fill any remaining frames
        while len(sequence) < total_frames:
            sequence.append(self._get_posture_parameters('upright'))

        return sequence[:total_frames]

    def _create_oil_change_sequence(self, total_frames: int) -> List[Dict]:
        """Create oil change task sequence"""
        sequence = []

        # Define task phases
        phases = [
            (0.0, 0.2, 'approach'),  # Approach car
            (0.2, 0.4, 'bend_to_engine'),  # Bend to engine
            (0.4, 0.6, 'work_underneath'),  # Work underneath
            (0.6, 0.8, 'stand_with_part'),  # Stand with oil filter
            (0.8, 1.0, 'dispose')  # Dispose of old oil
        ]

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Determine current phase
            current_phase = 'approach'
            phase_progress = 0
            for phase_start, phase_end, phase_name in phases:
                if phase_start <= progress < phase_end:
                    current_phase = phase_name
                    phase_progress = (progress - phase_start) / (phase_end - phase_start)
                    break

            # Generate posture based on phase
            if current_phase == 'approach':
                params = self._get_posture_parameters('upright')
                # Slight walking motion
                params['trunk_angle'] = 5 + 2 * np.sin(2 * np.pi * progress * 3)

            elif current_phase == 'bend_to_engine':
                # Smooth bend
                bend_amount = 60 * phase_progress
                params = self._get_posture_parameters('upright')
                params['trunk_angle'] = bend_amount
                params['trunk_flexion'] = bend_amount
                params['neck_angle'] = 20 + 20 * phase_progress

            elif current_phase == 'work_underneath':
                # Deep bent posture with arm movements
                params = self._get_posture_parameters('deep_bent')
                # Add tool manipulation motion
                arm_cycle = np.sin(2 * np.pi * phase_progress * 3)
                params['left_arm_angle'] = 90 + 30 * arm_cycle
                params['right_arm_angle'] = 90 - 30 * arm_cycle

            elif current_phase == 'stand_with_part':
                # Standing while holding part
                params = self._get_posture_parameters('upright')
                params['left_arm_angle'] = 45  # Holding part
                params['right_arm_angle'] = 30  # Supporting

            else:  # dispose
                params = self._get_posture_parameters('forward_bent')
                # Simulate pouring motion
                pour_cycle = np.sin(2 * np.pi * phase_progress * 2)
                params['trunk_angle'] = 30 + 15 * pour_cycle
                params['right_arm_angle'] = 60 + 20 * pour_cycle

            sequence.append(params)

        return sequence

    def _create_brake_repair_sequence(self, total_frames: int) -> List[Dict]:
        """Create brake repair task sequence"""
        sequence = []

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Brake repair involves crouching and reaching
            crouch_factor = (np.sin(2 * np.pi * progress * 0.5) + 1) / 2

            # Base is crouching posture
            params = self._get_posture_parameters('crouching')

            # Add tool manipulation
            tool_cycle = np.sin(2 * np.pi * progress * 3)
            params['left_arm_angle'] = 70 + 20 * tool_cycle
            params['right_arm_angle'] = 80 + 10 * tool_cycle

            # Add occasional trunk twist
            if 0.3 <= progress % 0.5 < 0.4:
                params['trunk_lateral'] = 20

            sequence.append(params)

        return sequence

    def _create_engine_work_sequence(self, total_frames: int) -> List[Dict]:
        """Create engine work task sequence"""
        sequence = []

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Engine work involves leaning over engine bay
            lean_cycle = np.sin(2 * np.pi * progress)

            params = self._get_posture_parameters('forward_bent')
            params['trunk_angle'] = 40 + 10 * lean_cycle
            params['neck_angle'] = 30 + 5 * lean_cycle

            # Arms reaching into engine
            left_arm_cycle = np.sin(2 * np.pi * progress * 1.5)
            right_arm_cycle = np.sin(2 * np.pi * progress * 1.5 + np.pi / 2)

            params['left_arm_angle'] = 80 + 20 * left_arm_cycle
            params['right_arm_angle'] = 80 + 20 * right_arm_cycle

            # Occasional overhead reaching
            if 0.4 <= progress % 0.8 < 0.5:
                params['left_arm_angle'] = 120
                params['right_arm_angle'] = 110

            sequence.append(params)

        return sequence

    def _create_tire_change_sequence(self, total_frames: int) -> List[Dict]:
        """Create tire change task sequence"""
        sequence = []

        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Tire change involves crouching and lifting
            crouch_progress = progress % 0.25 / 0.25  # Repeat every 25% of video

            if crouch_progress < 0.5:
                # Crouching to remove tire
                crouch_factor = crouch_progress * 2
                params = self._get_posture_parameters('crouching')
                params['trunk_angle'] = 30 * crouch_factor
                params['knee_flexion'] = 90 * crouch_factor
                params['left_arm_angle'] = 60 + 20 * np.sin(2 * np.pi * crouch_progress * 4)
                params['right_arm_angle'] = 60 + 20 * np.sin(2 * np.pi * crouch_progress * 4 + np.pi / 2)
            else:
                # Standing with tire
                stand_factor = (crouch_progress - 0.5) * 2
                params = self._get_posture_parameters('upright')
                params['left_arm_angle'] = 45  # Holding tire
                params['right_arm_angle'] = 30  # Supporting

            sequence.append(params)

        return sequence

    def _create_general_repair_sequence(self, total_frames: int) -> List[Dict]:
        """Create general repair task sequence"""
        sequence = []

        # Mix of different postures
        for frame_idx in range(total_frames):
            progress = frame_idx / total_frames

            # Cycle through different postures
            posture_index = int(progress * 5) % 5
            postures = ['upright', 'forward_bent', 'deep_bent', 'crouching', 'twisting']

            base_params = self._get_posture_parameters(postures[posture_index])

            # Add task-like movements
            tool_cycle = np.sin(2 * np.pi * progress * 2)
            base_params['left_arm_angle'] += 10 * tool_cycle
            base_params['right_arm_angle'] += 10 * np.cos(2 * np.pi * progress * 2)

            sequence.append(base_params)

        return sequence

    def _interpolate_postures(self, start: Dict, end: Dict, t: float) -> Dict:
        """Interpolate between two posture parameter sets"""
        interpolated = start.copy()

        # Interpolate scalar values
        for key in ['neck_angle', 'trunk_angle', 'trunk_flexion',
                    'trunk_lateral', 'left_arm_angle', 'right_arm_angle',
                    'left_arm_elevation', 'right_arm_elevation', 'knee_flexion']:
            if key in start and key in end:
                interpolated[key] = self._interpolate_value(start[key], end[key], t)

        # Interpolate head center (numpy array)
        if 'head_center' in start and 'head_center' in end:
            interpolated['head_center'] = (
                    start['head_center'] * (1 - t) + end['head_center'] * t
            )

        # Update posture label
        interpolated['posture_label'] = f"{start['posture_label']}_to_{end['posture_label']}"

        return interpolated

    def _interpolate_value(self, start: float, end: float, t: float) -> float:
        """Interpolate between two values with easing"""
        # Simple linear interpolation
        return start + (end - start) * t

    def _get_task_phase(self, frame_idx: int, total_frames: int, task_type: str) -> str:
        """Get descriptive phase of task"""
        progress = frame_idx / total_frames

        if task_type == "oil_change":
            if progress < 0.2:
                return "Approaching"
            elif progress < 0.4:
                return "Bending to engine"
            elif progress < 0.6:
                return "Working underneath"
            elif progress < 0.8:
                return "Standing with part"
            else:
                return "Disposing"

        elif task_type == "brake_repair":
            if progress < 0.3:
                return "Setting up"
            elif progress < 0.6:
                return "Removing brake pads"
            else:
                return "Installing new pads"

        elif task_type == "engine_work":
            if progress < 0.4:
                return "Diagnosing"
            elif progress < 0.7:
                return "Replacing parts"
            else:
                return "Testing"

        elif task_type == "tire_change":
            cycle = progress % 0.25 / 0.25
            if cycle < 0.5:
                return "Removing lug nuts"
            else:
                return "Lifting tire"

        else:
            return "Working"

    def _calculate_sequence_summary(self, frames: List[Dict]) -> Dict:
        """Calculate summary statistics for sequence"""
        if not frames:
            return {}

        # Extract angles
        neck_angles = [f['angles']['neck_angle'] for f in frames]
        trunk_flexions = [f['angles']['trunk_flexion'] for f in frames]
        arm_angles = [f['angles']['upper_arms_angle'] for f in frames]

        # Calculate percentiles
        percentiles = [10, 50, 90, 95]  # Added P10 for research

        return {
            'neck_angle': {
                'mean': float(np.mean(neck_angles)),
                'std': float(np.std(neck_angles)),
                'max': float(np.max(neck_angles)),
                'percentiles': {f'p{p}': float(np.percentile(neck_angles, p))
                                for p in percentiles}
            },
            'trunk_flexion': {
                'mean': float(np.mean(trunk_flexions)),
                'std': float(np.std(trunk_flexions)),
                'max': float(np.max(trunk_flexions)),
                'percentiles': {f'p{p}': float(np.percentile(trunk_flexions, p))
                                for p in percentiles}
            },
            'upper_arms_angle': {
                'mean': float(np.mean(arm_angles)),
                'std': float(np.std(arm_angles)),
                'max': float(np.max(arm_angles)),
                'percentiles': {f'p{p}': float(np.percentile(arm_angles, p))
                                for p in percentiles}
            },
            'time_proportions': {
                'trunk_flexion_>20': float(np.sum(np.array(trunk_flexions) > 20) / len(trunk_flexions)),
                'trunk_flexion_>45': float(np.sum(np.array(trunk_flexions) > 45) / len(trunk_flexions)),
                'trunk_flexion_>60': float(np.sum(np.array(trunk_flexions) > 60) / len(trunk_flexions))
            }
        }

    def _analyze_task_postures(self, frames: List[Dict], task_type: str) -> Dict:
        """Analyze postures for specific task"""
        summary = self._calculate_sequence_summary(frames)

        # Add task-specific analysis
        analysis = {
            'task_type': task_type,
            'total_frames': len(frames),
            'posture_summary': summary,
            'ergonomic_risk': self._assess_ergonomic_risk(summary),
            'recommendations': self._generate_task_recommendations(summary, task_type)
        }

        return analysis

    def _assess_ergonomic_risk(self, summary: Dict) -> Dict:
        """Assess ergonomic risk based on posture summary"""
        risk = {'level': 'low', 'factors': []}

        # Check trunk flexion using research thresholds
        trunk_p90 = summary['trunk_flexion']['percentiles']['p90']
        trunk_time_45 = summary['time_proportions']['trunk_flexion_>45']

        if trunk_p90 > 60 or trunk_time_45 > 0.3:
            risk['level'] = 'high'
            risk['factors'].append(f"High trunk flexion (P90: {trunk_p90:.0f}°, >45°: {trunk_time_45 * 100:.0f}%)")
        elif trunk_p90 > 45 or trunk_time_45 > 0.15:
            risk['level'] = 'medium'
            risk['factors'].append(f"Moderate trunk flexion (P90: {trunk_p90:.0f}°)")

        # Check neck angle
        neck_p90 = summary['neck_angle']['percentiles']['p90']
        if neck_p90 > 45:
            risk['level'] = 'high' if risk['level'] != 'high' else 'high'
            risk['factors'].append(f"High neck angle (P90: {neck_p90:.0f}°)")
        elif neck_p90 > 30:
            risk['level'] = 'medium' if risk['level'] == 'low' else risk['level']
            risk['factors'].append(f"Moderate neck angle (P90: {neck_p90:.0f}°)")

        # Check arm angles using research thresholds
        arms_p90 = summary['upper_arms_angle']['percentiles']['p90']
        if arms_p90 > 90:
            risk['level'] = 'high' if risk['level'] != 'high' else 'high'
            risk['factors'].append(f"High arm elevation (P90: {arms_p90:.0f}°)")
        elif arms_p90 > 60:
            risk['level'] = 'medium' if risk['level'] == 'low' else risk['level']
            risk['factors'].append(f"Moderate arm elevation (P90: {arms_p90:.0f}°)")

        return risk

    def _generate_task_recommendations(self, summary: Dict, task_type: str) -> List[str]:
        """Generate task-specific recommendations"""
        recommendations = []

        # General recommendations based on risk
        risk = self._assess_ergonomic_risk(summary)

        if risk['level'] == 'high':
            recommendations.append("IMMEDIATE ACTION: Implement ergonomic interventions")
            recommendations.append("Provide mechanical aids for bending/lifting")
            recommendations.append("Schedule frequent breaks during task")

        elif risk['level'] == 'medium':
            recommendations.append("INVESTIGATION NEEDED: Consider ergonomic improvements")
            recommendations.append("Train on proper lifting techniques")
            recommendations.append("Rotate between different tasks")

        # Task-specific recommendations
        if task_type == "oil_change":
            recommendations.append("Use lift or pit for under-car work")
            recommendations.append("Provide rolling stool for seated work")
            recommendations.append("Use extended tools to reduce reaching")

        elif task_type == "brake_repair":
            recommendations.append("Use wheel dolly for easier access")
            recommendations.append("Provide knee pads for crouching work")
            recommendations.append("Use power tools to reduce force exertion")

        elif task_type == "engine_work":
            recommendations.append("Adjust workbench height to reduce bending")
            recommendations.append("Use fender covers for comfortable leaning")
            recommendations.append("Organize tools for easy access")

        elif task_type == "tire_change":
            recommendations.append("Use tire trolley for moving tires")
            recommendations.append("Provide impact wrench for lug nuts")
            recommendations.append("Ensure proper lifting technique training")

        return recommendations


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic test videos for AutoPostureCV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate static posture video with research-aligned overlay
  python scripts/generate_test_video.py --type static --posture upright --duration 10 --output upright_posture.mp4

  # Generate dynamic sequence with research metrics
  python scripts/generate_test_video.py --type sequence --sequence bending_lifting --duration 30 --output bending_sequence.mp4

  # Generate automotive repair task with action level indicators
  python scripts/generate_test_video.py --type task --task oil_change --duration 60 --output oil_change_task.mp4

  # Generate multiple test videos for validation
  python scripts/generate_test_video.py --batch --output test_videos/

  # Quick test with research-aligned metrics
  python scripts/generate_test_video.py --quick --output quick_test.mp4
        """
    )

    parser.add_argument('--type', type=str, default='static',
                        choices=['static', 'sequence', 'task'],
                        help='Type of video to generate')
    parser.add_argument('--posture', type=str, default='upright',
                        choices=['upright', 'forward_bent', 'deep_bent',
                                 'overhead', 'crouching', 'twisting',
                                 'arm_high', 'trunk_flexed'],
                        help='Posture type for static video')
    parser.add_argument('--sequence', type=str, default='bending_lifting',
                        choices=['bending_lifting', 'overhead_work',
                                 'crouching', 'mixed'],
                        help='Sequence type for dynamic video')
    parser.add_argument('--task', type=str, default='oil_change',
                        choices=['oil_change', 'brake_repair', 'engine_work',
                                 'tire_change', 'general_repair'],
                        help='Task type for task video')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Duration in seconds')
    parser.add_argument('--output', type=str, required=True,
                        help='Output file or directory')
    parser.add_argument('--width', type=int, default=1280,
                        help='Video width in pixels')
    parser.add_argument('--height', type=int, default=720,
                        help='Video height in pixels')
    parser.add_argument('--fps', type=int, default=30,
                        help='Frames per second')
    parser.add_argument('--batch', action='store_true',
                        help='Generate batch of test videos')
    parser.add_argument('--quick', action='store_true',
                        help='Generate quick test video (5 seconds)')

    args = parser.parse_args()

    if args.quick:
        args.duration = 5.0
        logger.info("Generating quick test video (5 seconds)")

    # Initialize generator
    generator = TestVideoGenerator(args.width, args.height, args.fps)

    if args.batch:
        # Generate batch of videos
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Generating batch of test videos in {output_dir}")

        # Generate static postures
        postures = ['upright', 'forward_bent', 'deep_bent', 'crouching', 'twisting',
                    'arm_high', 'trunk_flexed']
        for posture in postures:
            output_path = output_dir / f"static_{posture}.mp4"
            logger.info(f"Generating {posture} posture...")
            generator.generate_static_posture(str(output_path), 10.0, posture)

        # Generate sequences
        sequences = ['bending_lifting', 'overhead_work', 'crouching']
        for sequence in sequences:
            output_path = output_dir / f"sequence_{sequence}.mp4"
            logger.info(f"Generating {sequence} sequence...")
            generator.generate_dynamic_sequence(str(output_path), 20.0, sequence)

        # Generate tasks
        tasks = ['oil_change', 'brake_repair', 'engine_work', 'tire_change']
        for task in tasks:
            output_path = output_dir / f"task_{task}.mp4"
            logger.info(f"Generating {task} task...")
            generator.generate_automotive_repair_task(str(output_path), 30.0, task)

        logger.info(f"Batch generation complete. Files saved to {output_dir}")

        # Create batch summary with research info
        summary = {
            'generated': datetime.now().isoformat(),
            'videos': [],
            'statistics': {
                'total_videos': len(postures) + len(sequences) + len(tasks),
                'static_postures': len(postures),
                'sequences': len(sequences),
                'tasks': len(tasks),
                'total_duration': 10 * len(postures) + 20 * len(sequences) + 30 * len(tasks)
            },
            'research_aligned': True,
            'thresholds': {
                'arm_elevation': ARM_ELEVATION_THRESHOLDS,
                'trunk_flexion': TRUNK_FLEXION_THRESHOLDS,
                'velocity_low': VELOCITY_LOW_MAX,
                'velocity_high': VELOCITY_HIGH_MIN,
                'action_levels': ACTION_LEVELS
            }
        }

        summary_file = output_dir / 'batch_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(f"Batch summary saved to {summary_file}")

    else:
        # Generate single video
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if args.type == 'static':
            logger.info(f"Generating static {args.posture} posture video with research overlay")
            ground_truth = generator.generate_static_posture(
                str(output_path), args.duration, args.posture
            )

        elif args.type == 'sequence':
            logger.info(f"Generating {args.sequence} sequence video with research metrics")
            ground_truth = generator.generate_dynamic_sequence(
                str(output_path), args.duration, args.sequence
            )

        elif args.type == 'task':
            logger.info(f"Generating {args.task} task video with action level indicators")
            ground_truth = generator.generate_automotive_repair_task(
                str(output_path), args.duration, args.task
            )

        # Print research-aligned summary
        print("\n" + "=" * 70)
        print("TEST VIDEO GENERATION COMPLETE - RESEARCH ALIGNED")
        print("=" * 70)
        print(f"Video: {output_path}")
        print(f"Type: {args.type}")
        print(f"Duration: {args.duration} seconds")
        print(f"Resolution: {args.width}x{args.height}")
        print(f"FPS: {args.fps}")

        if ground_truth:
            if 'research_summary' in ground_truth:
                print("\n" + "=" * 70)
                print("RESEARCH METRICS SUMMARY")
                print("=" * 70)

                research = ground_truth['research_summary']

                # Arm elevation
                if 'arm_elevation' in research:
                    arm = research['arm_elevation']
                    print(f"\nArm Elevation:")
                    print(f"  P10: {arm['p10']:.1f}°  P50: {arm['p50']:.1f}°  "
                          f"P90: {arm['p90']:.1f}°  P95: {arm['p95']:.1f}°")
                    print(f"  Time >30°: {arm['time_above_30']:.1f}%  "
                          f"Time >60°: {arm['time_above_60']:.1f}%")

                # Trunk flexion
                if 'trunk_flexion' in research:
                    trunk = research['trunk_flexion']
                    print(f"\nTrunk Flexion:")
                    print(f"  P10: {trunk['p10']:.1f}°  P50: {trunk['p50']:.1f}°  "
                          f"P90: {trunk['p90']:.1f}°  P95: {trunk['p95']:.1f}°")
                    print(f"  Time >45°: {trunk['time_above_45']:.1f}%")

                # Action levels
                if 'action_levels_exceeded' in research:
                    print(f"\nAction Levels:")
                    flags = research['action_levels_exceeded']
                    if flags['arm_30']:
                        print(f"  ⚠️ Arm >30° exceeded (>50% time)")
                    if flags['arm_60']:
                        print(f"  ⚠️ Arm >60° exceeded (>10% time)")
                    if flags['trunk_45']:
                        print(f"  ⚠️ Trunk >45° exceeded (>12.5% time)")
                    if not any(flags.values()):
                        print(f"  ✓ All action levels within limits")

        print("=" * 70)


if __name__ == "__main__":
    main()