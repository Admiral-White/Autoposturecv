"""
Video preprocessing and camera calibration module for AutoPostureCV
=====================================================================

Provides comprehensive video preprocessing and camera calibration capabilities:
- Video format conversion and normalization
- Frame extraction with various sampling strategies
- Multi-camera calibration
- Lens distortion correction
- Video stabilization
- Batch processing
- GPU acceleration support
- Progress tracking
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import json
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from tqdm import tqdm
import pickle

from .utils import setup_logging, validate_video_file

logger = setup_logging()


class VideoPreprocessor:
    """
    Advanced video preprocessing for pose estimation.

    Features:
    - Video normalization (FPS, resolution, codec)
    - Frame extraction with multiple sampling strategies
    - Video denoising and enhancement
    - GPU acceleration support
    - Batch processing
    - Progress tracking with tqdm
    """

    def __init__(self, config: Dict):
        """
        Initialize the video preprocessor.

        Args:
            config: Configuration dictionary containing:
                - system: System settings (fps, resolution)
                - preprocessing: Preprocessing options
                - performance: Performance settings
        """
        self.config = config

        # System settings
        system_config = config.get('system', {})
        self.target_fps = system_config.get('fps', 30)
        self.target_resolution = tuple(system_config.get('resolution', [1920, 1080]))
        self.num_cameras = system_config.get('num_cameras', 1)

        # Preprocessing settings
        pre_config = config.get('preprocessing', {})
        self.denoise = pre_config.get('denoise', True)
        self.denoise_strength = pre_config.get('denoise_strength', 10)
        self.enhance_contrast = pre_config.get('enhance_contrast', False)
        self.normalize_illumination = pre_config.get('normalize_illumination', False)
        self.stabilize = pre_config.get('stabilize', False)

        # Performance settings
        perf_config = config.get('performance', {})
        self.use_gpu = perf_config.get('use_gpu', False) and self._check_gpu_availability()
        self.num_threads = perf_config.get('num_threads', 4)
        self.batch_size = perf_config.get('batch_size', 32)

        # Initialize GPU if available
        if self.use_gpu:
            self._init_gpu()

        # Video codecs
        self.codecs = {
            'mp4': cv2.VideoWriter_fourcc(*'mp4v'),
            'avi': cv2.VideoWriter_fourcc(*'XVID'),
            'mov': cv2.VideoWriter_fourcc(*'mp4v'),
            'mkv': cv2.VideoWriter_fourcc(*'X264')
        }

        logger.info(f"VideoPreprocessor initialized (GPU: {self.use_gpu})")

    def _check_gpu_availability(self) -> bool:
        """Check if GPU is available for OpenCV operations."""
        try:
            count = cv2.cuda.getCudaEnabledDeviceCount()
            return count > 0
        except:
            return False

    def _init_gpu(self):
        """Initialize GPU for OpenCV."""
        try:
            cv2.cuda.setDevice(0)
            logger.info("GPU initialized for OpenCV")
        except Exception as e:
            logger.warning(f"GPU initialization failed: {e}")
            self.use_gpu = False

    def preprocess_video(self, input_path: str, output_path: str,
                        progress_callback: Optional[callable] = None) -> bool:
        """
        Preprocess video: normalize FPS, resolution, apply enhancements.

        Args:
            input_path: Path to input video
            output_path: Path to save preprocessed video
            progress_callback: Optional callback for progress updates

        Returns:
            True if successful
        """
        try:
            # Validate input
            validate_video_file(input_path)

            # Open video
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                logger.error(f"Failed to open video: {input_path}")
                return False

            # Get video properties
            original_fps = cap.get(cv2.CAP_PROP_FPS)
            original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            logger.info(f"Input video: {original_width}x{original_height} @ {original_fps:.2f}fps, {total_frames} frames")

            # Determine output codec based on extension
            output_ext = Path(output_path).suffix.lower()[1:]
            fourcc = self.codecs.get(output_ext, cv2.VideoWriter_fourcc(*'mp4v'))

            # Setup output video writer
            out = cv2.VideoWriter(
                output_path,
                fourcc,
                self.target_fps,
                self.target_resolution
            )

            if not out.isOpened():
                logger.error(f"Failed to create output video: {output_path}")
                cap.release()
                return False

            # Calculate frame sampling for FPS adjustment
            frame_interval = max(1, round(original_fps / self.target_fps))

            # Process frames
            frame_count = 0
            processed_count = 0
            pbar = tqdm(total=total_frames, desc="Preprocessing video")

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Apply preprocessing to selected frames
                if frame_count % frame_interval == 0:
                    processed_frame = self._preprocess_frame(frame)
                    out.write(processed_frame)
                    processed_count += 1

                frame_count += 1
                pbar.update(1)

                if progress_callback:
                    progress_callback(frame_count / total_frames)

            pbar.close()
            cap.release()
            out.release()

            logger.info(f"Preprocessed {processed_count} frames to {output_path}")
            return True

        except Exception as e:
            logger.error(f"Video preprocessing failed: {e}", exc_info=True)
            return False

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply preprocessing to a single frame.

        Args:
            frame: Input frame

        Returns:
            Processed frame
        """
        processed = frame.copy()

        # Resize if needed
        h, w = processed.shape[:2]
        if (w, h) != self.target_resolution:
            processed = cv2.resize(processed, self.target_resolution)

        # Apply denoising
        if self.denoise:
            if self.use_gpu:
                # GPU-accelerated denoising
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(processed)
                gpu_frame = cv2.cuda.fastNlMeansDenoisingColored(
                    gpu_frame, None, self.denoise_strength, self.denoise_strength, 7, 21
                )
                processed = gpu_frame.download()
            else:
                # CPU denoising
                processed = cv2.fastNlMeansDenoisingColored(
                    processed, None, self.denoise_strength, self.denoise_strength, 7, 21
                )

        # Enhance contrast
        if self.enhance_contrast:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Normalize illumination
        if self.normalize_illumination:
            processed = self._normalize_illumination(processed)

        return processed

    def _normalize_illumination(self, frame: np.ndarray) -> np.ndarray:
        """
        Normalize illumination across the frame.

        Args:
            frame: Input frame

        Returns:
            Illumination-normalized frame
        """
        # Convert to grayscale for illumination estimation
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Estimate illumination using large Gaussian blur
        illumination = cv2.GaussianBlur(gray, (0, 0), 50)

        # Normalize
        normalized = cv2.divide(gray.astype(np.float32),
                               illumination.astype(np.float32),
                               scale=255)
        normalized = np.clip(normalized, 0, 255).astype(np.uint8)

        # Convert back to BGR
        return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

    def extract_frames(self, video_path: str, output_dir: str,
                      method: str = 'uniform', num_frames: Optional[int] = None,
                      frame_interval: int = 1, quality: int = 95) -> List[str]:
        """
        Extract frames from video with various sampling strategies.

        Args:
            video_path: Path to video file
            output_dir: Directory to save frames
            method: Sampling method ('uniform', 'interval', 'keyframes')
            num_frames: Number of frames to extract (for uniform sampling)
            frame_interval: Extract every Nth frame (for interval sampling)
            quality: JPEG quality (0-100)

        Returns:
            List of extracted frame paths
        """
        validate_video_file(video_path)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_paths = []

        # Determine frames to extract based on method
        if method == 'uniform' and num_frames:
            # Uniform sampling
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        elif method == 'interval':
            # Interval sampling
            indices = range(0, total_frames, frame_interval)
        elif method == 'keyframes':
            # Keyframe extraction (I-frames)
            indices = self._detect_keyframes(cap)
        else:
            # Default to interval sampling
            indices = range(0, total_frames, frame_interval)

        # Extract frames
        pbar = tqdm(total=len(indices), desc="Extracting frames")

        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if ret:
                frame_path = output_path / f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                frame_paths.append(str(frame_path))

            pbar.update(1)

        pbar.close()
        cap.release()

        logger.info(f"Extracted {len(frame_paths)} frames to {output_dir}")
        return frame_paths

    def _detect_keyframes(self, cap: cv2.VideoCapture) -> List[int]:
        """
        Detect keyframes (I-frames) in video.

        Args:
            cap: OpenCV VideoCapture object

        Returns:
            List of keyframe indices
        """
        keyframes = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for i in range(total_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                break

            # Simple keyframe detection based on frame difference
            if i > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i-1)
                _, prev_frame = cap.read()

                diff = cv2.absdiff(frame, prev_frame)
                mean_diff = np.mean(diff)

                if mean_diff > 50:  # Threshold for scene change
                    keyframes.append(i)
            else:
                keyframes.append(i)

        return keyframes

    def batch_preprocess(self, input_dir: str, output_dir: str,
                        file_pattern: str = "*.mp4") -> Dict[str, bool]:
        """
        Batch preprocess multiple videos.

        Args:
            input_dir: Directory containing input videos
            output_dir: Directory for preprocessed videos
            file_pattern: Pattern to match video files

        Returns:
            Dictionary mapping filenames to success status
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Find video files
        video_files = list(input_path.glob(file_pattern))
        for ext in ['*.avi', '*.mov', '*.mkv']:
            video_files.extend(input_path.glob(ext))

        if not video_files:
            logger.warning(f"No video files found in {input_dir}")
            return {}

        logger.info(f"Found {len(video_files)} videos to process")

        results = {}

        # Process videos in parallel
        with ProcessPoolExecutor(max_workers=self.num_threads) as executor:
            futures = {}
            for video_file in video_files:
                output_file = output_path / f"processed_{video_file.name}"
                future = executor.submit(
                    self.preprocess_video,
                    str(video_file),
                    str(output_file)
                )
                futures[future] = video_file.name

            for future in tqdm(futures, desc="Batch processing"):
                video_name = futures[future]
                try:
                    results[video_name] = future.result()
                except Exception as e:
                    logger.error(f"Failed to process {video_name}: {e}")
                    results[video_name] = False

        # Summary
        successful = sum(1 for r in results.values() if r)
        logger.info(f"Batch processing complete: {successful}/{len(results)} successful")

        return results


class CameraCalibrator:
    """
    Advanced camera calibration for multi-view setups.

    Features:
    - Single and stereo camera calibration
    - Multi-camera calibration
    - Distortion correction
    - Calibration parameter export/import
    - Undistortion with different algorithms
    - Support for various calibration patterns
    """

    def __init__(self, config: Dict):
        """
        Initialize the camera calibrator.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.num_cameras = config.get('system', {}).get('num_cameras', 1)
        self.calibration_data = {}

        # Calibration settings
        calib_config = config.get('calibration', {})
        self.chessboard_size = tuple(calib_config.get('chessboard_size', (9, 6)))
        self.square_size = calib_config.get('square_size', 25)  # mm
        self.calibration_flags = calib_config.get('calibration_flags', 0)

        # Prepare object points
        self.objp = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:self.chessboard_size[0],
                                     0:self.chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= self.square_size

        # Termination criteria
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        logger.info(f"CameraCalibrator initialized with chessboard size {self.chessboard_size}")

    def calibrate_from_images(self, image_paths: List[str],
                             camera_id: Optional[str] = None) -> Dict:
        """
        Calibrate camera using images from files.

        Args:
            image_paths: List of paths to calibration images
            camera_id: Optional camera identifier

        Returns:
            Dictionary with calibration parameters
        """
        # Load images
        images = []
        for path in image_paths:
            img = cv2.imread(path)
            if img is not None:
                images.append(img)

        return self.calibrate_camera(images, camera_id)

    def calibrate_camera(self, images: List[np.ndarray],
                        camera_id: Optional[str] = None) -> Dict:
        """
        Calibrate camera using chessboard pattern.

        Args:
            images: List of calibration images
            camera_id: Optional camera identifier

        Returns:
            Dictionary with camera matrix and distortion coefficients
        """
        obj_points = []  # 3D points in real world
        img_points = []  # 2D points in image plane
        image_shape = None

        successful_images = 0

        for img in tqdm(images, desc="Detecting chessboards"):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            if image_shape is None:
                image_shape = gray.shape[::-1]

            # Find chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)

            if ret:
                obj_points.append(self.objp)

                # Refine corner positions
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                img_points.append(corners2)
                successful_images += 1

        if successful_images == 0:
            logger.error("No chessboard patterns found in calibration images")
            return {}

        logger.info(f"Found chessboards in {successful_images}/{len(images)} images")

        # Calibrate camera
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, image_shape, None, None,
            flags=self.calibration_flags
        )

        # Calculate reprojection error
        mean_error = self._calculate_reprojection_error(
            obj_points, img_points, rvecs, tvecs, camera_matrix, dist_coeffs
        )

        calibration_data = {
            'camera_id': camera_id or 'camera_0',
            'camera_matrix': camera_matrix.tolist(),
            'distortion_coefficients': dist_coeffs.tolist(),
            'rotation_vectors': [r.tolist() for r in rvecs],
            'translation_vectors': [t.tolist() for t in tvecs],
            'reprojection_error': float(ret),
            'mean_reprojection_error': float(mean_error),
            'image_width': image_shape[0],
            'image_height': image_shape[1],
            'num_images_used': successful_images,
            'chessboard_size': self.chessboard_size,
            'square_size_mm': self.square_size,
            'calibration_date': datetime.now().isoformat()
        }

        # Store calibration data
        cam_id = camera_id or f"camera_{len(self.calibration_data)}"
        self.calibration_data[cam_id] = calibration_data

        logger.info(f"Camera {cam_id} calibrated with reprojection error: {ret:.4f}")
        return calibration_data

    def _calculate_reprojection_error(self, obj_points, img_points, rvecs, tvecs,
                                     camera_matrix, dist_coeffs) -> float:
        """
        Calculate mean reprojection error.

        Returns:
            Mean reprojection error in pixels
        """
        mean_error = 0
        for i in range(len(obj_points)):
            img_points2, _ = cv2.projectPoints(
                obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
            )
            error = cv2.norm(img_points[i], img_points2, cv2.NORM_L2) / len(img_points2)
            mean_error += error

        return mean_error / len(obj_points)

    def calibrate_stereo(self, left_images: List[np.ndarray],
                        right_images: List[np.ndarray],
                        left_id: str = 'left', right_id: str = 'right') -> Dict:
        """
        Calibrate stereo camera setup.

        Args:
            left_images: Images from left camera
            right_images: Images from right camera
            left_id: Identifier for left camera
            right_id: Identifier for right camera

        Returns:
            Dictionary with stereo calibration parameters
        """
        # First calibrate individual cameras
        left_calib = self.calibrate_camera(left_images, left_id)
        right_calib = self.calibrate_camera(right_images, right_id)

        if not left_calib or not right_calib:
            logger.error("Individual camera calibration failed")
            return {}

        # Prepare points for stereo calibration
        obj_points = []
        img_points_left = []
        img_points_right = []

        for left_img, right_img in zip(left_images, right_images):
            gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

            ret_left, corners_left = cv2.findChessboardCorners(
                gray_left, self.chessboard_size, None
            )
            ret_right, corners_right = cv2.findChessboardCorners(
                gray_right, self.chessboard_size, None
            )

            if ret_left and ret_right:
                obj_points.append(self.objp)

                corners_left = cv2.cornerSubPix(
                    gray_left, corners_left, (11, 11), (-1, -1), self.criteria
                )
                corners_right = cv2.cornerSubPix(
                    gray_right, corners_right, (11, 11), (-1, -1), self.criteria
                )

                img_points_left.append(corners_left)
                img_points_right.append(corners_right)

        if len(obj_points) < 5:
            logger.error(f"Only {len(obj_points)} valid stereo pairs found")
            return {}

        # Perform stereo calibration
        image_shape = gray_left.shape[::-1]
        ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
            obj_points, img_points_left, img_points_right,
            np.array(left_calib['camera_matrix']),
            np.array(left_calib['distortion_coefficients']),
            np.array(right_calib['camera_matrix']),
            np.array(right_calib['distortion_coefficients']),
            image_shape,
            criteria=self.criteria,
            flags=cv2.CALIB_FIX_INTRINSIC
        )

        stereo_data = {
            'left_camera': left_calib,
            'right_camera': right_calib,
            'rotation_matrix': R.tolist(),
            'translation_vector': T.tolist(),
            'essential_matrix': E.tolist(),
            'fundamental_matrix': F.tolist(),
            'stereo_error': float(ret),
            'num_pairs_used': len(obj_points)
        }

        logger.info(f"Stereo calibration completed with error: {ret:.4f}")
        return stereo_data

    def undistort_image(self, image: np.ndarray, camera_id: str,
                       alpha: float = 1.0) -> np.ndarray:
        """
        Remove lens distortion from image using stored calibration.

        Args:
            image: Input image
            camera_id: Camera identifier
            alpha: Free scaling parameter (0=all pixels valid, 1=all source pixels preserved)

        Returns:
            Undistorted image
        """
        if camera_id not in self.calibration_data:
            logger.error(f"No calibration data for camera {camera_id}")
            return image

        calib = self.calibration_data[camera_id]
        camera_matrix = np.array(calib['camera_matrix'])
        dist_coeffs = np.array(calib['distortion_coefficients'])

        h, w = image.shape[:2]

        # Get optimal new camera matrix
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coeffs, (w, h), alpha, (w, h)
        )

        # Undistort
        if self.config.get('performance', {}).get('use_gpu', False):
            # GPU-accelerated undistortion
            gpu_image = cv2.cuda_GpuMat()
            gpu_image.upload(image)
            gpu_map1 = cv2.cuda_GpuMat()
            gpu_map2 = cv2.cuda_GpuMat()

            map1, map2 = cv2.initUndistortRectifyMap(
                camera_matrix, dist_coeffs, None, new_camera_matrix, (w, h), cv2.CV_32FC1
            )
            gpu_map1.upload(map1)
            gpu_map2.upload(map2)

            gpu_undistorted = cv2.cuda.remap(gpu_image, gpu_map1, gpu_map2, cv2.INTER_LINEAR)
            undistorted = gpu_undistorted.download()
        else:
            # CPU undistortion
            undistorted = cv2.undistort(image, camera_matrix, dist_coeffs, None, new_camera_matrix)

        # Crop to valid region
        x, y, w, h = roi
        undistorted = undistorted[y:y+h, x:x+w]

        return undistorted

    def undistort_video(self, input_path: str, output_path: str,
                       camera_id: str, progress_callback: Optional[callable] = None) -> bool:
        """
        Undistort entire video using stored calibration.

        Args:
            input_path: Path to input video
            output_path: Path to output video
            camera_id: Camera identifier
            progress_callback: Optional progress callback

        Returns:
            True if successful
        """
        if camera_id not in self.calibration_data:
            logger.error(f"No calibration data for camera {camera_id}")
            return False

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video: {input_path}")
            return False

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Setup output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Process frames
        pbar = tqdm(total=total_frames, desc="Undistorting video")
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            undistorted = self.undistort_image(frame, camera_id)
            out.write(undistorted)

            frame_count += 1
            pbar.update(1)

            if progress_callback:
                progress_callback(frame_count / total_frames)

        pbar.close()
        cap.release()
        out.release()

        logger.info(f"Undistorted video saved to {output_path}")
        return True

    def save_calibration(self, filepath: str, camera_id: Optional[str] = None):
        """
        Save calibration data to file.

        Args:
            filepath: Path to save calibration data
            camera_id: Specific camera to save (None for all)
        """
        data_to_save = self.calibration_data if camera_id is None else {
            camera_id: self.calibration_data[camera_id]
        }

        with open(filepath, 'w') as f:
            json.dump(data_to_save, f, indent=2)

        logger.info(f"Calibration data saved to {filepath}")

    def load_calibration(self, filepath: str):
        """
        Load calibration data from file.

        Args:
            filepath: Path to calibration data
        """
        with open(filepath, 'r') as f:
            data = json.load(f)

        self.calibration_data.update(data)
        logger.info(f"Loaded calibration data for {len(data)} cameras from {filepath}")

    def generate_calibration_report(self, output_dir: str, camera_id: Optional[str] = None):
        """
        Generate HTML calibration report.

        Args:
            output_dir: Output directory
            camera_id: Specific camera to report (None for all)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        cameras_to_report = [camera_id] if camera_id else self.calibration_data.keys()

        for cam_id in cameras_to_report:
            if cam_id not in self.calibration_data:
                continue

            calib = self.calibration_data[cam_id]

            # Create HTML report
            html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Camera Calibration Report - {cam_id}</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    h1 {{ color: #2C3E50; }}
                    table {{ border-collapse: collapse; width: 100%; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #4CAF50; color: white; }}
                    .matrix {{ font-family: monospace; }}
                </style>
            </head>
            <body>
                <h1>Camera Calibration Report - {cam_id}</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                
                <h2>Calibration Parameters</h2>
                <table>
                    <tr><th>Parameter</th><th>Value</th></tr>
                    <tr><td>Chessboard Size</td><td>{calib['chessboard_size']}</td></tr>
                    <tr><td>Square Size</td><td>{calib['square_size_mm']} mm</td></tr>
                    <tr><td>Images Used</td><td>{calib['num_images_used']}</td></tr>
                    <tr><td>Reprojection Error</td><td>{calib['reprojection_error']:.4f}</td></tr>
                    <tr><td>Mean Reprojection Error</td><td>{calib.get('mean_reprojection_error', 'N/A')}</td></tr>
                </table>
                
                <h2>Camera Matrix</h2>
                <pre class="matrix">{json.dumps(calib['camera_matrix'], indent=2)}</pre>
                
                <h2>Distortion Coefficients</h2>
                <pre class="matrix">{json.dumps(calib['distortion_coefficients'], indent=2)}</pre>
            </body>
            </html>
            """

            report_path = output_path / f"calibration_report_{cam_id}.html"
            with open(report_path, 'w') as f:
                f.write(html)

            logger.info(f"Calibration report saved to {report_path}")