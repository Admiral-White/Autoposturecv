# src/video/annotator.py
"""
Framework-Aware Video Annotator
================================

Creates annotated videos with real-time overlay of posture and
framework-specific metrics. The overlay adapts based on which
frameworks are enabled.

Features:
    - Real-time angle display with color-coded risk levels
    - Framework-specific metric panels
    - Skeleton overlay with joint connections
    - Action level warnings
    - Timestamp and frame counter
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import logging
from datetime import datetime

from src.utils import ensure_dir
from src.constants import (
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ACTION_LEVELS
)

# Setup module logger
logger = logging.getLogger(__name__)


class VideoAnnotator:
    """
    Creates annotated videos with real-time posture overlay.

    This class adds visual overlays to videos showing joint angles,
    risk levels, and framework-specific metrics in real-time. The
    overlay content adapts based on which frameworks are enabled.

    Example:
        >>> annotator = VideoAnnotator('output/')
        >>> annotator.annotate_video('video.mp4', angles_df, results, ['HIPE'])
    """

    def __init__(self, output_dir: str):
        """
        Initialize the video annotator.

        Args:
            output_dir: Directory to save annotated videos
        """
        self.output_dir = Path(output_dir)
        ensure_dir(self.output_dir)

        # Color definitions
        self.colors = {
            'low_risk': (0, 255, 0),        # Green
            'moderate_risk': (0, 255, 255),  # Yellow
            'high_risk': (0, 165, 255),     # Orange
            'very_high_risk': (0, 0, 255),   # Red
            'neutral': (255, 255, 255),      # White
            'text': (255, 255, 255),         # White
            'text_dark': (0, 0, 0),          # Black
            'background': (0, 0, 0),         # Black
            'background_transparent': (0, 0, 0),  # Will apply alpha
            'warning': (0, 0, 255),          # Red
            'success': (0, 255, 0),          # Green
            'info': (255, 255, 0),           # Cyan
            'panel': (50, 50, 50),           # Dark gray
            'panel_header': (100, 100, 100),  # Light gray
            'skeleton': (0, 255, 0),         # Green
            'joint': (0, 0, 255)              # Red
        }

        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale_small = 0.4
        self.font_scale_medium = 0.5
        self.font_scale_large = 0.7
        self.font_thickness = 1
        self.font_thickness_bold = 2

        # Panel dimensions
        self.panel_width = 350
        self.panel_margin = 10
        self.line_height = 25

        # Skeleton connections (MediaPipe Pose connections)
        self.skeleton_connections = [
            # Torso
            (11, 12),  # left_shoulder - right_shoulder
            (11, 23),  # left_shoulder - left_hip
            (12, 24),  # right_shoulder - right_hip
            (23, 24),  # left_hip - right_hip

            # Left arm
            (11, 13),  # left_shoulder - left_elbow
            (13, 15),  # left_elbow - left_wrist
            (15, 17),  # left_wrist - left_pinky
            (15, 19),  # left_wrist - left_index

            # Right arm
            (12, 14),  # right_shoulder - right_elbow
            (14, 16),  # right_elbow - right_wrist
            (16, 18),  # right_wrist - right_pinky
            (16, 20),  # right_wrist - right_index

            # Left leg
            (23, 25),  # left_hip - left_knee
            (25, 27),  # left_knee - left_ankle
            (27, 29),  # left_ankle - left_heel
            (27, 31),  # left_ankle - left_foot_index

            # Right leg
            (24, 26),  # right_hip - right_knee
            (26, 28),  # right_knee - right_ankle
            (28, 30),  # right_ankle - right_heel
            (28, 32),  # right_ankle - right_foot_index

            # Face/head (simplified)
            (0, 1),    # nose - left_eye_inner
            (0, 4),    # nose - right_eye_inner
            (1, 2),    # left_eye_inner - left_eye
            (2, 3),    # left_eye - left_eye_outer
            (4, 5),    # right_eye_inner - right_eye
            (5, 6),    # right_eye - right_eye_outer
            (1, 7),    # left_eye_inner - left_ear
            (4, 8),    # right_eye_inner - right_ear
        ]

        logger.info(f"🎥 VideoAnnotator initialized (output: {output_dir})")

    def annotate_video(self,
                       video_path: str,
                       angles_df: pd.DataFrame,
                       results: Dict[str, Any],
                       enabled_frameworks: List[str],
                       pose_data: Optional[pd.DataFrame] = None) -> str:
        """
        Create annotated video with framework-specific overlays.

        Args:
            video_path: Path to input video
            angles_df: DataFrame with angle data
            results: Combined results from orchestrator
            enabled_frameworks: List of enabled frameworks
            pose_data: Optional DataFrame with pose landmark data for skeleton

        Returns:
            Path to annotated video file
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"🎥 Creating annotated video with {', '.join(enabled_frameworks)} overlays")
        logger.info(f"{'=' * 60}")

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            raise RuntimeError(f"Could not open video: {video_path}")

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logger.info(f"Video properties: {width}x{height} @ {fps:.2f}fps, {total_frames} frames")

        # Create output video writer
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f'annotated_{timestamp}.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        # Process frames
        frame_idx = 0
        max_frames = min(len(angles_df), total_frames)

        # Progress tracking
        progress_interval = max(1, max_frames // 10)  # 10% increments

        while cap.isOpened() and frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            # Get angles for current frame
            frame_angles = self._get_frame_angles(angles_df, frame_idx)

            # Get pose landmarks for current frame if available
            frame_landmarks = self._get_frame_landmarks(pose_data, frame_idx) if pose_data is not None else None

            # Draw skeleton if pose data available
            if frame_landmarks is not None:
                frame = self._draw_skeleton(frame, frame_landmarks)

            # Add overlays based on enabled frameworks
            frame = self._add_base_overlay(frame, frame_angles, frame_idx, fps, width, height)

            if 'HIPE' in enabled_frameworks:
                frame = self._add_hipe_overlay(frame, frame_angles, results.get('HIPE', {}), width, height)

            if 'RULA' in enabled_frameworks:
                frame = self._add_rula_overlay(frame, frame_angles, results.get('RULA', {}), width, height)

            if 'REBA' in enabled_frameworks:
                frame = self._add_reba_overlay(frame, frame_angles, results.get('REBA', {}), width, height)

            if 'RAMP' in enabled_frameworks:
                frame = self._add_ramp_overlay(frame, frame_angles, results.get('RAMP', {}), width, height)

            # Add timestamp and frame info
            frame = self._add_info_overlay(frame, frame_idx, fps, width, height)

            out.write(frame)
            frame_idx += 1

            # Progress logging
            if frame_idx % progress_interval == 0:
                progress = (frame_idx / max_frames) * 100
                logger.debug(f"  Progress: {progress:.1f}% ({frame_idx}/{max_frames} frames)")

        cap.release()
        out.release()

        logger.info(f"✅ Annotated video saved to: {output_path}")

        return str(output_path)

    def _get_frame_angles(self, angles_df: pd.DataFrame, frame_idx: int) -> Dict[str, float]:
        """
        Get angles for a specific frame.

        Args:
            angles_df: DataFrame with angle data
            frame_idx: Frame index

        Returns:
            Dictionary of angles for this frame
        """
        if frame_idx >= len(angles_df):
            return {}

        frame_angles = {}
        for col in angles_df.columns:
            if col.endswith('_angle'):
                value = angles_df.iloc[frame_idx].get(col)
                if pd.notna(value):
                    # Convert numpy types to Python float
                    frame_angles[col] = float(value)

        return frame_angles

    def _get_frame_landmarks(self, pose_df: pd.DataFrame, frame_idx: int) -> Dict[int, Tuple[int, int]]:
        """
        Extract pose landmarks for a specific frame.

        Args:
            pose_df: DataFrame with pose landmark data
            frame_idx: Frame index

        Returns:
            Dictionary mapping landmark indices to (x, y) pixel coordinates
        """
        if frame_idx >= len(pose_df):
            return {}

        landmarks = {}
        frame = pose_df.iloc[frame_idx]

        # Look for landmark columns in format 'landmark_{idx}_x', 'landmark_{idx}_y'
        for col in pose_df.columns:
            if col.startswith('landmark_') and col.endswith('_x'):
                idx = int(col.split('_')[1])
                x_col = f'landmark_{idx}_x'
                y_col = f'landmark_{idx}_y'

                if x_col in pose_df.columns and y_col in pose_df.columns:
                    x_val = frame.get(x_col)
                    y_val = frame.get(y_col)

                    if pd.notna(x_val) and pd.notna(y_val):
                        # Convert normalized coordinates to pixel coordinates
                        # Assuming landmarks are normalized 0-1
                        if 0 <= x_val <= 1 and 0 <= y_val <= 1:
                            x = int(x_val * self.frame_width) if hasattr(self, 'frame_width') else int(x_val * 1920)
                            y = int(y_val * self.frame_height) if hasattr(self, 'frame_height') else int(y_val * 1080)
                            landmarks[idx] = (x, y)

        return landmarks

    def _draw_skeleton(self, frame: np.ndarray, landmarks: Dict[int, Tuple[int, int]]) -> np.ndarray:
        """
        Draw skeleton overlay on frame.

        Args:
            frame: Video frame
            landmarks: Dictionary of landmark positions

        Returns:
            Frame with skeleton drawn
        """
        # Store frame dimensions for coordinate conversion
        self.frame_height, self.frame_width = frame.shape[:2]

        # Draw connections
        for connection in self.skeleton_connections:
            idx1, idx2 = connection
            if idx1 in landmarks and idx2 in landmarks:
                pt1 = landmarks[idx1]
                pt2 = landmarks[idx2]
                cv2.line(frame, pt1, pt2, self.colors['skeleton'], 2)

        # Draw joints
        for idx, pos in landmarks.items():
            cv2.circle(frame, pos, 4, self.colors['joint'], -1)

        return frame

    def _add_base_overlay(self,
                          frame: np.ndarray,
                          frame_angles: Dict[str, float],
                          frame_idx: int,
                          fps: float,
                          width: int,
                          height: int) -> np.ndarray:
        """
        Add base overlay (joint angles, system info).

        Args:
            frame: Video frame
            frame_angles: Angles for this frame
            frame_idx: Frame index
            fps: Frames per second
            width: Frame width
            height: Frame height

        Returns:
            Frame with base overlay
        """
        # Create semi-transparent overlay for text background
        overlay = frame.copy()
        alpha = 0.7

        # Draw background panel for key angles (top-left)
        panel_x = self.panel_margin
        panel_y = self.panel_margin
        panel_width = self.panel_width
        panel_height = 180

        cv2.rectangle(overlay,
                     (panel_x, panel_y),
                     (panel_x + panel_width, panel_y + panel_height),
                     self.colors['panel'],
                     -1)

        # Add title
        title_y = panel_y + 25
        cv2.putText(overlay, "AutoPostureCV",
                   (panel_x + 10, title_y),
                   self.font, self.font_scale_large,
                   self.colors['text'], self.font_thickness_bold)

        # Add frame info
        info_y = title_y + 25
        cv2.putText(overlay, f"Frame: {frame_idx}",
                   (panel_x + 10, info_y),
                   self.font, self.font_scale_medium,
                   self.colors['text'], self.font_thickness)

        # Add key angles with color coding
        angle_y = info_y + 25
        key_joints = [
            ('left_elbow_angle', 'L Elbow'),
            ('right_elbow_angle', 'R Elbow'),
            ('trunk_angle', 'Trunk'),
            ('left_shoulder_abduction_angle', 'L Shoulder'),
            ('right_shoulder_abduction_angle', 'R Shoulder')
        ]

        for joint, label in key_joints:
            if joint in frame_angles:
                angle = frame_angles[joint]
                color = self._get_angle_color(angle)

                # Draw colored square indicator
                cv2.rectangle(overlay,
                             (panel_x + 10, angle_y - 15),
                             (panel_x + 20, angle_y - 5),
                             color, -1)

                cv2.putText(overlay, f"{label}: {angle:.1f}°",
                           (panel_x + 30, angle_y),
                           self.font, self.font_scale_medium,
                           self.colors['text'], self.font_thickness)
                angle_y += 25

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def _add_hipe_overlay(self,
                          frame: np.ndarray,
                          frame_angles: Dict[str, float],
                          hipe_results: Dict,
                          width: int,
                          height: int) -> np.ndarray:
        """
        Add HIPE-specific overlay.

        Args:
            frame: Video frame
            frame_angles: Angles for this frame
            hipe_results: HIPE framework results
            width: Frame width
            height: Frame height

        Returns:
            Frame with HIPE overlay
        """
        overlay = frame.copy()
        alpha = 0.7

        # Draw HIPE panel on right side
        panel_x = width - self.panel_width - self.panel_margin
        panel_y = self.panel_margin
        panel_height = 220

        cv2.rectangle(overlay,
                     (panel_x, panel_y),
                     (panel_x + self.panel_width, panel_y + panel_height),
                     self.colors['panel'],
                     -1)

        # Add HIPE title
        title_y = panel_y + 25
        cv2.putText(overlay, "HIPE Research Metrics",
                   (panel_x + 10, title_y),
                   self.font, self.font_scale_medium,
                   self.colors['info'], self.font_thickness_bold)

        # Add arm elevation status
        y_pos = title_y + 30

        # Left arm
        if 'left_elbow_angle' in frame_angles:
            angle = frame_angles['left_elbow_angle']
            color = self._get_angle_color(angle)

            # Draw colored indicator
            cv2.rectangle(overlay,
                         (panel_x + 10, y_pos - 12),
                         (panel_x + 20, y_pos - 2),
                         color, -1)

            cv2.putText(overlay, f"L Arm: {angle:.1f}°",
                       (panel_x + 30, y_pos),
                       self.font, self.font_scale_medium,
                       self.colors['text'], self.font_thickness)
            y_pos += 22

        # Right arm
        if 'right_elbow_angle' in frame_angles:
            angle = frame_angles['right_elbow_angle']
            color = self._get_angle_color(angle)

            cv2.rectangle(overlay,
                         (panel_x + 10, y_pos - 12),
                         (panel_x + 20, y_pos - 2),
                         color, -1)

            cv2.putText(overlay, f"R Arm: {angle:.1f}°",
                       (panel_x + 30, y_pos),
                       self.font, self.font_scale_medium,
                       self.colors['text'], self.font_thickness)
            y_pos += 22

        # Trunk
        if 'trunk_angle' in frame_angles:
            angle = frame_angles['trunk_angle']
            color = self._get_trunk_color(angle)

            cv2.rectangle(overlay,
                         (panel_x + 10, y_pos - 12),
                         (panel_x + 20, y_pos - 2),
                         color, -1)

            cv2.putText(overlay, f"Trunk: {angle:.1f}°",
                       (panel_x + 30, y_pos),
                       self.font, self.font_scale_medium,
                       self.colors['text'], self.font_thickness)
            y_pos += 25

        # Add action level warnings
        action_levels = hipe_results.get('action_levels', {})
        if action_levels:
            cv2.putText(overlay, "Action Levels:",
                       (panel_x + 10, y_pos),
                       self.font, self.font_scale_small,
                       self.colors['text'], self.font_thickness)
            y_pos += 20

            for flag, exceeded in action_levels.items():
                if exceeded:
                    # Format flag name for display
                    if '30_exceeded' in flag:
                        text = "⚠️ Arm >30°"
                    elif '60_exceeded' in flag:
                        text = "⚠️ Arm >60°"
                    elif 'trunk_45_exceeded' in flag:
                        text = "⚠️ Trunk >45°"
                    else:
                        text = flag.replace('_', ' ').replace('exceeded', '⚠️')

                    cv2.putText(overlay, text[:20],
                               (panel_x + 15, y_pos),
                               self.font, self.font_scale_small,
                               self.colors['warning'], self.font_thickness_bold)
                    y_pos += 18

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def _add_rula_overlay(self,
                          frame: np.ndarray,
                          frame_angles: Dict[str, float],
                          rula_results: Dict,
                          width: int,
                          height: int) -> np.ndarray:
        """
        Add RULA-specific overlay.

        Args:
            frame: Video frame
            frame_angles: Angles for this frame
            rula_results: RULA framework results
            width: Frame width
            height: Frame height

        Returns:
            Frame with RULA overlay
        """
        overlay = frame.copy()
        alpha = 0.7

        # Draw RULA panel below HIPE panel
        panel_x = width - self.panel_width - self.panel_margin
        panel_y = 240  # Below HIPE panel
        panel_height = 150

        cv2.rectangle(overlay,
                     (panel_x, panel_y),
                     (panel_x + self.panel_width, panel_y + panel_height),
                     self.colors['panel'],
                     -1)

        # Add RULA title
        title_y = panel_y + 25
        cv2.putText(overlay, "RULA Assessment",
                   (panel_x + 10, title_y),
                   self.font, self.font_scale_medium,
                   self.colors['info'], self.font_thickness_bold)

        # Get current RULA score if available
        y_pos = title_y + 30

        # In a real implementation, you would calculate per-frame RULA scores
        # For now, show overall results
        metrics = rula_results.get('metrics', {})
        mean_score = metrics.get('mean_score', 0)

        # Color code based on score
        if mean_score <= 3:
            score_color = self.colors['success']
            risk_text = "Acceptable"
        elif mean_score <= 5:
            score_color = self.colors['moderate_risk']
            risk_text = "Investigate"
        else:
            score_color = self.colors['warning']
            risk_text = "Immediate Action"

        cv2.putText(overlay, f"Score: {mean_score:.1f}/7",
                   (panel_x + 10, y_pos),
                   self.font, self.font_scale_large,
                   score_color, self.font_thickness_bold)
        y_pos += 25

        cv2.putText(overlay, f"Risk: {risk_text}",
                   (panel_x + 10, y_pos),
                   self.font, self.font_scale_medium,
                   self.colors['text'], self.font_thickness)

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def _add_reba_overlay(self,
                          frame: np.ndarray,
                          frame_angles: Dict[str, float],
                          reba_results: Dict,
                          width: int,
                          height: int) -> np.ndarray:
        """
        Add REBA-specific overlay.

        Args:
            frame: Video frame
            frame_angles: Angles for this frame
            reba_results: REBA framework results
            width: Frame width
            height: Frame height

        Returns:
            Frame with REBA overlay
        """
        overlay = frame.copy()
        alpha = 0.7

        # Draw REBA panel below RULA panel
        panel_x = width - self.panel_width - self.panel_margin
        panel_y = 400  # Below RULA panel
        panel_height = 150

        cv2.rectangle(overlay,
                     (panel_x, panel_y),
                     (panel_x + self.panel_width, panel_y + panel_height),
                     self.colors['panel'],
                     -1)

        # Add REBA title
        title_y = panel_y + 25
        cv2.putText(overlay, "REBA Assessment",
                   (panel_x + 10, title_y),
                   self.font, self.font_scale_medium,
                   self.colors['info'], self.font_thickness_bold)

        # Get current REBA score if available
        y_pos = title_y + 30

        metrics = reba_results.get('metrics', {})
        mean_score = metrics.get('mean_score', 0)

        # Color code based on score
        if mean_score <= 3:
            score_color = self.colors['success']
            risk_text = "Negligible/Low"
        elif mean_score <= 7:
            score_color = self.colors['moderate_risk']
            risk_text = "Medium"
        elif mean_score <= 10:
            score_color = self.colors['high_risk']
            risk_text = "High"
        else:
            score_color = self.colors['warning']
            risk_text = "Very High"

        cv2.putText(overlay, f"Score: {mean_score:.1f}/15",
                   (panel_x + 10, y_pos),
                   self.font, self.font_scale_large,
                   score_color, self.font_thickness_bold)
        y_pos += 25

        cv2.putText(overlay, f"Risk: {risk_text}",
                   (panel_x + 10, y_pos),
                   self.font, self.font_scale_medium,
                   self.colors['text'], self.font_thickness)

        # Add action level
        action_levels = reba_results.get('action_levels', {})
        if action_levels:
            y_pos += 25
            # Find current action level
            for level, data in action_levels.items():
                if data.get('proportion', 0) > 0:
                    cv2.putText(overlay, f"Action: {data.get('action', '')[:20]}",
                               (panel_x + 10, y_pos),
                               self.font, self.font_scale_small,
                               self.colors['text'], self.font_thickness)
                    break

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def _add_ramp_overlay(self,
                          frame: np.ndarray,
                          frame_angles: Dict[str, float],
                          ramp_results: Dict,
                          width: int,
                          height: int) -> np.ndarray:
        """
        Add RAMP-specific overlay.

        Args:
            frame: Video frame
            frame_angles: Angles for this frame
            ramp_results: RAMP framework results
            width: Frame width
            height: Frame height

        Returns:
            Frame with RAMP overlay
        """
        overlay = frame.copy()
        alpha = 0.7

        # Draw RAMP panel below REBA panel
        panel_x = width - self.panel_width - self.panel_margin
        panel_y = 560  # Below REBA panel
        panel_height = 130

        cv2.rectangle(overlay,
                     (panel_x, panel_y),
                     (panel_x + self.panel_width, panel_y + panel_height),
                     self.colors['panel'],
                     -1)

        # Add RAMP title
        title_y = panel_y + 25
        cv2.putText(overlay, "RAMP Assessment",
                   (panel_x + 10, title_y),
                   self.font, self.font_scale_medium,
                   self.colors['info'], self.font_thickness_bold)

        # Get current RAMP score if available
        y_pos = title_y + 30

        metrics = ramp_results.get('metrics', {})
        mean_score = metrics.get('mean_score', 0)

        # Color code based on score
        if mean_score < 3:
            score_color = self.colors['success']
            risk_text = "Low Risk"
        elif mean_score < 4:
            score_color = self.colors['moderate_risk']
            risk_text = "Medium Risk"
        elif mean_score < 5:
            score_color = self.colors['high_risk']
            risk_text = "High Risk"
        else:
            score_color = self.colors['warning']
            risk_text = "Very High"

        cv2.putText(overlay, f"Score: {mean_score:.1f}/5",
                   (panel_x + 10, y_pos),
                   self.font, self.font_scale_large,
                   score_color, self.font_thickness_bold)
        y_pos += 25

        cv2.putText(overlay, f"Risk: {risk_text}",
                   (panel_x + 10, y_pos),
                   self.font, self.font_scale_medium,
                   self.colors['text'], self.font_thickness)

        # Add urgent action indicator if applicable
        time_by_risk = ramp_results.get('time_by_risk_level', {})
        urgent = time_by_risk.get('urgent_action', 0) * 100

        if urgent > 10:
            y_pos += 25
            cv2.putText(overlay, f"⚠️ Urgent: {urgent:.0f}% time",
                       (panel_x + 10, y_pos),
                       self.font, self.font_scale_small,
                       self.colors['warning'], self.font_thickness_bold)

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def _add_info_overlay(self,
                          frame: np.ndarray,
                          frame_idx: int,
                          fps: float,
                          width: int,
                          height: int) -> np.ndarray:
        """
        Add timestamp and info overlay.

        Args:
            frame: Video frame
            frame_idx: Frame index
            fps: Frames per second
            width: Frame width
            height: Frame height

        Returns:
            Frame with info overlay
        """
        overlay = frame.copy()
        alpha = 0.5

        # Draw semi-transparent bar at bottom
        bar_height = 30
        cv2.rectangle(overlay,
                     (0, height - bar_height),
                     (width, height),
                     self.colors['panel'],
                     -1)

        # Add timestamp
        timestamp = frame_idx / fps
        time_str = f"Time: {int(timestamp // 60):02d}:{int(timestamp % 60):02d}.{int((timestamp % 1) * 100):02d}"

        cv2.putText(overlay, time_str,
                   (10, height - 10),
                   self.font, self.font_scale_medium,
                   self.colors['text'], self.font_thickness)

        # Add frame count
        cv2.putText(overlay, f"Frame: {frame_idx}",
                   (width - 150, height - 10),
                   self.font, self.font_scale_medium,
                   self.colors['text'], self.font_thickness)

        # Blend overlay
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return frame

    def _get_angle_color(self, angle: float) -> Tuple[int, int, int]:
        """
        Get color based on arm elevation risk level.

        Args:
            angle: Arm elevation angle

        Returns:
            BGR color tuple
        """
        if angle < 30:
            return self.colors['low_risk']
        elif angle < 60:
            return self.colors['moderate_risk']
        elif angle < 90:
            return self.colors['high_risk']
        else:
            return self.colors['very_high_risk']

    def _get_trunk_color(self, angle: float) -> Tuple[int, int, int]:
        """
        Get color based on trunk flexion risk level.

        Args:
            angle: Trunk flexion angle

        Returns:
            BGR color tuple
        """
        if angle < 30:
            return self.colors['low_risk']
        elif angle < 45:
            return self.colors['moderate_risk']
        elif angle < 60:
            return self.colors['high_risk']
        else:
            return self.colors['very_high_risk']