"""
Video preprocessing and camera calibration module
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from .utils import setup_logging, validate_video_file

logger = setup_logging()


class VideoPreprocessor:
    """Preprocess video files for analysis"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.target_fps = config.get('system', {}).get('fps', 30)
        self.target_resolution = config.get('system', {}).get('resolution', [1920, 1080])
    
    def preprocess_video(self, input_path: str, output_path: str) -> bool:
        """Preprocess video: resize, adjust FPS, denoise
        
        Args:
            input_path: Path to input video
            output_path: Path to save preprocessed video
        
        Returns:
            True if successful
        """
        try:
            validate_video_file(input_path)
            
            cap = cv2.VideoCapture(input_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Setup output video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                output_path,
                fourcc,
                self.target_fps,
                tuple(self.target_resolution)
            )
            
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Resize if needed
                if (width, height) != tuple(self.target_resolution):
                    frame = cv2.resize(frame, tuple(self.target_resolution))
                
                # Apply denoising
                frame = cv2.fastNlMeansDenoisingColored(frame, None, 10, 10, 7, 21)
                
                out.write(frame)
                frame_count += 1
            
            cap.release()
            out.release()
            
            logger.info(f"Preprocessed {frame_count} frames: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Video preprocessing failed: {e}")
            return False
    
    def extract_frames(self, video_path: str, output_dir: str, 
                      frame_interval: int = 1) -> List[str]:
        """Extract frames from video
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save frames
            frame_interval: Extract every Nth frame
        
        Returns:
            List of extracted frame paths
        """
        validate_video_file(video_path)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        frame_paths = []
        frame_idx = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx % frame_interval == 0:
                frame_path = output_path / f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                frame_paths.append(str(frame_path))
            
            frame_idx += 1
        
        cap.release()
        logger.info(f"Extracted {len(frame_paths)} frames to {output_dir}")
        return frame_paths


class CameraCalibrator:
    """Camera calibration for multi-view setup"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.num_cameras = config.get('system', {}).get('num_cameras', 3)
        self.calibration_data = {}
    
    def calibrate_camera(self, images: List[np.ndarray], 
                        chessboard_size: Tuple[int, int] = (9, 6)) -> Dict:
        """Calibrate camera using chessboard pattern
        
        Args:
            images: List of calibration images
            chessboard_size: Chessboard pattern size (width, height)
        
        Returns:
            Dictionary with camera matrix and distortion coefficients
        """
        # Prepare object points
        objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        
        obj_points = []  # 3D points in real world
        img_points = []  # 2D points in image plane
        
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Find chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
            
            if ret:
                obj_points.append(objp)
                
                # Refine corner positions
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                img_points.append(corners2)
        
        if len(obj_points) == 0:
            logger.error("No chessboard patterns found in calibration images")
            return {}
        
        # Calibrate camera
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, gray.shape[::-1], None, None
        )
        
        calibration_data = {
            'camera_matrix': camera_matrix.tolist(),
            'distortion_coefficients': dist_coeffs.tolist(),
            'rotation_vectors': [r.tolist() for r in rvecs],
            'translation_vectors': [t.tolist() for t in tvecs],
            'reprojection_error': ret
        }
        
        logger.info(f"Camera calibrated with reprojection error: {ret:.4f}")
        return calibration_data
    
    def undistort_image(self, image: np.ndarray, camera_matrix: np.ndarray,
                       dist_coeffs: np.ndarray) -> np.ndarray:
        """Remove lens distortion from image
        
        Args:
            image: Input image
            camera_matrix: Camera intrinsic matrix
            dist_coeffs: Distortion coefficients
        
        Returns:
            Undistorted image
        """
        h, w = image.shape[:2]
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coeffs, (w, h), 1, (w, h)
        )
        
        undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, 
                                    None, new_camera_matrix)
        
        # Crop image
        x, y, w, h = roi
        undistorted = undistorted[y:y+h, x:x+w]
        
        return undistorted
