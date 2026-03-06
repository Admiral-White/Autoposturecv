import mediapipe as mp
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Generator
import cv2
from scipy import interpolate
from scipy.spatial.transform import Rotation
from .utils import setup_logging, calculate_percentiles
from .constants import JOINT_INDICES
import time

logger = setup_logging()


class PoseEstimator:
    """Robust pose estimation with occlusion handling and fallback mechanisms"""

    def __init__(self, config: Dict):
        self.config = config
        self.pose_config = config.get('pose_estimation', {})
        self.setup_models()
        self.landmark_history = []
        self.max_history = 10

    def setup_models(self):
        """Initialize pose estimation models"""
        try:
            # Try new MediaPipe API (v0.10+)
            import mediapipe as mp
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
        except AttributeError:
            # Fallback for older MediaPipe versions
            try:
                from mediapipe.python.solutions import pose as mp_pose
                from mediapipe.python.solutions import drawing_utils as mp_drawing
                self.mp_pose = mp_pose
                self.mp_drawing = mp_drawing
            except ImportError:
                raise ImportError(
                    "MediaPipe pose module not found. Please install: pip install mediapipe>=0.10.14"
                )

        self.mediapipe_pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.pose_config.get('model_complexity', 2),
            smooth_landmarks=self.pose_config.get('smooth_landmarks', True),
            enable_segmentation=False,
            smooth_segmentation=False,
            min_detection_confidence=self.pose_config.get('min_detection_confidence', 0.7),
            min_tracking_confidence=self.pose_config.get('min_tracking_confidence', 0.5)
        )

        # Initialize fallback model placeholder
        self.fallback_model = None
        self.initialize_fallback_model()

    def initialize_fallback_model(self):
        """Fallback model not available - MMPose incompatible with Python 3.12"""
        self.fallback_model = None
        logger.info("Using MediaPipe exclusively (MMPose not compatible with Python 3.12)")

    def estimate_pose_frame(self, frame: np.ndarray, frame_idx: int = 0) -> Dict:
        """Estimate pose from single frame with confidence-based fallback"""
        # Input validation
        if frame is None or frame.size == 0:
            logger.error("Invalid frame: empty or None")
            return self._empty_result(frame_idx)
        
        if frame.ndim != 3:
            logger.error(f"Invalid frame dimensions: expected 3D, got {frame.ndim}D")
            return self._empty_result(frame_idx)
        
        if frame.shape[2] != 3:
            logger.error(f"Invalid frame channels: expected 3, got {frame.shape[2]}")
            return self._empty_result(frame_idx)
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Primary estimation
        start_time = time.time()
        results = self.mediapipe_pose.process(frame_rgb)
        primary_time = time.time() - start_time

        if results.pose_landmarks:
            landmarks = self.extract_landmarks_mediapipe(results.pose_landmarks)
            confidence = self.calculate_landmark_confidence(landmarks)

            # Check if fallback is needed
            if confidence['average'] < self.pose_config.get('min_confidence_threshold', 0.7):
                logger.debug(f"Low confidence ({confidence['average']:.2f}) - using fallback")
                landmarks = self.apply_fallback_estimation(frame_rgb, landmarks)
                confidence = self.calculate_landmark_confidence(landmarks)

            # Apply temporal smoothing
            landmarks = self.apply_temporal_smoothing(landmarks, frame_idx)

            return {
                'frame_idx': frame_idx,
                'landmarks': landmarks,
                'confidence': confidence,
                'timestamp': frame_idx / self.config.get('system', {}).get('fps', 30),
                'processing_time': primary_time,
                'estimation_method': 'mediapipe' if confidence['average'] >= 0.7 else 'fallback'
            }

        # No landmarks detected - try fallback
        logger.debug("No landmarks detected - using fallback model")
        landmarks = self.apply_fallback_estimation(frame_rgb, None)

        if landmarks:
            confidence = self.calculate_landmark_confidence(landmarks)
            return {
                'frame_idx': frame_idx,
                'landmarks': landmarks,
                'confidence': confidence,
                'timestamp': frame_idx / self.config.get('system', {}).get('fps', 30),
                'processing_time': primary_time,
                'estimation_method': 'fallback'
            }

        # Return empty result
        return {
            'frame_idx': frame_idx,
            'landmarks': None,
            'confidence': {'average': 0.0, 'min': 0.0, 'max': 0.0, 'std': 0.0},
            'timestamp': frame_idx / self.config.get('system', {}).get('fps', 30),
            'processing_time': primary_time,
            'estimation_method': 'none'
        }

    def extract_landmarks_mediapipe(self, pose_landmarks) -> Dict[int, Dict[str, float]]:
        """Extract landmarks from MediaPipe results"""
        landmarks = {}
        for idx, landmark in enumerate(pose_landmarks.landmark):
            landmarks[idx] = {
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z if hasattr(landmark, 'z') else 0.0,
                'visibility': landmark.visibility
            }
        return landmarks

    def apply_fallback_estimation(self, frame_rgb: np.ndarray,
                                  initial_landmarks: Optional[Dict]) -> Optional[Dict]:
        """Fallback not available - return initial landmarks"""
        return initial_landmarks

    def calculate_landmark_confidence(self, landmarks: Dict) -> Dict[str, float]:
        """Calculate comprehensive confidence metrics"""
        if not landmarks:
            return {'average': 0.0, 'min': 0.0, 'max': 0.0, 'std': 0.0}

        visibilities = [lm['visibility'] for lm in landmarks.values()]
        return {
            'average': float(np.mean(visibilities)),
            'min': float(np.min(visibilities)),
            'max': float(np.max(visibilities)),
            'std': float(np.std(visibilities)),
            'reliable_joints': int(np.sum(np.array(visibilities) > 0.7))
        }

    def apply_temporal_smoothing(self, landmarks: Dict, frame_idx: int) -> Dict:
        """Apply temporal smoothing to reduce jitter"""
        self.landmark_history.append((frame_idx, landmarks))

        # Keep only recent history
        if len(self.landmark_history) > self.max_history:
            self.landmark_history.pop(0)

        if len(self.landmark_history) < 3:
            return landmarks

        # Apply weighted average smoothing
        smoothed_landmarks = {}
        for joint_idx in landmarks.keys():
            x_vals = []
            y_vals = []
            z_vals = []
            weights = []

            for hist_idx, (hist_frame, hist_landmarks) in enumerate(self.landmark_history):
                if joint_idx in hist_landmarks:
                    weight = 1.0 / (abs(frame_idx - hist_frame) + 1)
                    x_vals.append(hist_landmarks[joint_idx]['x'] * weight)
                    y_vals.append(hist_landmarks[joint_idx]['y'] * weight)
                    z_vals.append(hist_landmarks[joint_idx]['z'] * weight)
                    weights.append(weight)

            if weights:
                total_weight = sum(weights)
                smoothed_landmarks[joint_idx] = {
                    'x': sum(x_vals) / total_weight,
                    'y': sum(y_vals) / total_weight,
                    'z': sum(z_vals) / total_weight,
                    'visibility': landmarks[joint_idx]['visibility']
                }
            else:
                smoothed_landmarks[joint_idx] = landmarks[joint_idx]

        return smoothed_landmarks
    
    def _empty_result(self, frame_idx: int) -> Dict:
        """Return empty result structure"""
        return {
            'frame_idx': frame_idx,
            'landmarks': None,
            'confidence': {'average': 0.0, 'min': 0.0, 'max': 0.0, 'std': 0.0},
            'timestamp': frame_idx / self.config.get('system', {}).get('fps', 30),
            'processing_time': 0.0,
            'estimation_method': 'none'
        }

    def process_video_batch(self, video_path: str, batch_size: int = 32) -> Generator:
        """Process video in batches for memory efficiency"""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        frame_indices = []
        batch_count = 0

        logger.info(f"Processing video: {video_path} ({total_frames} frames)")

        while True:
            ret, frame = cap.read()
            if not ret:
                if frames:
                    yield self.process_batch(frames, frame_indices, fps)
                break

            frames.append(frame)
            frame_indices.append(int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)

            if len(frames) >= batch_size:
                yield self.process_batch(frames, frame_indices, fps)
                frames = []
                frame_indices = []
                batch_count += 1

                if batch_count % 10 == 0:
                    logger.info(f"Processed {batch_count * batch_size}/{total_frames} frames")

        cap.release()

    def process_batch(self, frames: List[np.ndarray], frame_indices: List[int],
                      fps: float) -> List[Dict]:
        """Process a batch of frames"""
        batch_results = []

        for frame, frame_idx in zip(frames, frame_indices):
            result = self.estimate_pose_frame(frame, frame_idx)
            batch_results.append(result)

        return batch_results


class MultiViewPoseEstimator:
    """Multi-camera pose estimation with 3D reconstruction"""

    def __init__(self, config: Dict, camera_matrices: List[np.ndarray]):
        self.config = config
        self.camera_matrices = camera_matrices
        self.pose_estimators = [PoseEstimator(config) for _ in camera_matrices]

    def estimate_3d_pose(self, frames: List[np.ndarray], frame_idx: int) -> Dict:
        """Estimate 3D pose from multiple camera views"""
        if len(frames) != len(self.camera_matrices):
            raise ValueError(f"Expected {len(self.camera_matrices)} frames, got {len(frames)}")

        # Get 2D poses from each view
        view_results = []
        for i, (frame, estimator) in enumerate(zip(frames, self.pose_estimators)):
            result = estimator.estimate_pose_frame(frame, frame_idx)
            view_results.append(result)

        # Reconstruct 3D pose using triangulation
        landmarks_3d = self.triangulate_landmarks(view_results)

        # Calculate confidence from all views
        overall_confidence = self.calculate_overall_confidence(view_results)

        return {
            'frame_idx': frame_idx,
            'landmarks_3d': landmarks_3d,
            'view_results': view_results,
            'confidence': overall_confidence,
            'timestamp': frame_idx / self.config.get('system', {}).get('fps', 30)
        }

    def triangulate_landmarks(self, view_results: List[Dict]) -> Dict[int, Dict[str, float]]:
        """Triangulate 3D landmarks from multiple 2D views"""
        landmarks_3d = {}

        for joint_idx in range(33):  # MediaPipe has 33 landmarks
            points_2d = []
            projection_matrices = []

            for i, result in enumerate(view_results):
                if result['landmarks'] and joint_idx in result['landmarks']:
                    lm = result['landmarks'][joint_idx]
                    # Convert normalized coordinates to pixel coordinates
                    # (assuming camera resolution is known)
                    point_2d = np.array([lm['x'], lm['y']])
                    points_2d.append(point_2d)
                    projection_matrices.append(self.camera_matrices[i])

            if len(points_2d) >= 2:
                # Perform triangulation
                point_3d = self.triangulate_points(points_2d, projection_matrices)
                landmarks_3d[joint_idx] = {
                    'x': float(point_3d[0]),
                    'y': float(point_3d[1]),
                    'z': float(point_3d[2]),
                    'reprojection_error': self.calculate_reprojection_error(
                        point_3d, points_2d, projection_matrices
                    )
                }

        return landmarks_3d

    def triangulate_points(self, points_2d: List[np.ndarray],
                           projection_matrices: List[np.ndarray]) -> np.ndarray:
        """Triangulate 3D point from multiple 2D observations"""
        # Convert to homogeneous coordinates
        points_homo = [np.append(p, 1) for p in points_2d]

        # Build linear system
        A = []
        for P, x in zip(projection_matrices, points_homo):
            A.append(x[0] * P[2, :] - P[0, :])
            A.append(x[1] * P[2, :] - P[1, :])

        A = np.array(A)

        # Solve using SVD
        U, S, Vt = np.linalg.svd(A)
        point_3d_homo = Vt[-1, :]
        point_3d = point_3d_homo[:3] / point_3d_homo[3]

        return point_3d

    def calculate_reprojection_error(self, point_3d: np.ndarray,
                                     points_2d: List[np.ndarray],
                                     projection_matrices: List[np.ndarray]) -> float:
        """Calculate reprojection error for a 3D point"""
        errors = []
        point_3d_homo = np.append(point_3d, 1)

        for P, point_2d in zip(projection_matrices, points_2d):
            point_proj = P @ point_3d_homo
            point_proj = point_proj[:2] / point_proj[2]
            error = np.linalg.norm(point_proj - point_2d)
            errors.append(error)

        return float(np.mean(errors)) if errors else 0.0

    def calculate_overall_confidence(self, view_results: List[Dict]) -> Dict[str, float]:
        """Calculate overall confidence from multiple views"""
        confidences = [r['confidence']['average'] for r in view_results if r['landmarks']]

        if not confidences:
            return {'average': 0.0, 'min': 0.0, 'max': 0.0, 'std': 0.0}

        return {
            'average': float(np.mean(confidences)),
            'min': float(np.min(confidences)),
            'max': float(np.max(confidences)),
            'std': float(np.std(confidences)),
            'views_used': len(confidences)
        }


    def get_supported_joints(self) -> List[str]:
        """
        Get list of all joints supported by the pose estimator.

        Returns:
            List of joint names
        """
        from .constants import JOINT_INDICES
        return list(JOINT_INDICES.keys())