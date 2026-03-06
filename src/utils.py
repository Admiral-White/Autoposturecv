import os
import yaml
import json
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
import pickle
from datetime import datetime
import cv2


def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """Setup comprehensive logging configuration"""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)

    logger = logging.getLogger('autoposturecv')
    logger.setLevel(getattr(logging, log_level.upper()))

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file with support for multiple files.

    Args:
        config_path: Path to main config file or directory

    Returns:
        Configuration dictionary
    """

    config = {}

    # Load main config
    if os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

    # Load additional thresholds if they exist
    base_dir = os.path.dirname(config_path)
    thresholds_path = os.path.join(base_dir, 'thresholds.yaml')

    if os.path.exists(thresholds_path):
        with open(thresholds_path, 'r') as f:
            thresholds = yaml.safe_load(f)
            # Merge thresholds into config
            if 'thresholds' not in config:
                config['thresholds'] = {}
            config['thresholds'].update(thresholds)

    return config


def save_results(data: Any, output_path: str, format: str = 'json'):
    """Save analysis results with validation"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        if format == 'json':
            with open(output_path, 'w') as f:
                # Handle numpy arrays and pandas objects
                def json_serializer(obj):
                    if isinstance(obj, (np.integer, np.floating)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, pd.Timestamp):
                        return obj.isoformat()
                    elif isinstance(obj, datetime):
                        return obj.isoformat()
                    elif pd.isna(obj):
                        return None
                    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

                json.dump(data, f, default=json_serializer, indent=2)

        elif format == 'csv':
            if isinstance(data, pd.DataFrame):
                data.to_csv(output_path, index=False)
            else:
                pd.DataFrame([data]).to_csv(output_path, index=False)

        elif format == 'pickle':
            with open(output_path, 'wb') as f:
                pickle.dump(data, f)

        logger = logging.getLogger('autoposturecv')
        logger.info(f"Results saved to {output_path}")

    except Exception as e:
        logger = logging.getLogger('autoposturecv')
        logger.error(f"Failed to save results to {output_path}: {str(e)}")
        raise


def calculate_percentiles(data: np.ndarray, percentiles: List[float]) -> Dict[str, float]:
    """Calculate specified percentiles with error handling"""
    if len(data) == 0:
        return {f'p{p}': 0.0 for p in percentiles}

    data_clean = data[~np.isnan(data)]
    if len(data_clean) == 0:
        return {f'p{p}': 0.0 for p in percentiles}

    try:
        results = {}
        for p in percentiles:
            results[f'p{p}'] = float(np.percentile(data_clean, p))
        return results
    except Exception as e:
        logging.getLogger('autoposturecv').warning(f"Percentile calculation failed: {e}")
        return {f'p{p}': 0.0 for p in percentiles}


def time_proportion(data: np.ndarray, thresholds: List[float]) -> Dict[str, Dict[str, float]]:
    """Calculate proportion of time spent beyond threshold values"""
    results = {}
    total_samples = len(data)

    if total_samples == 0:
        return {f'>{t}deg': {'count': 0, 'proportion': 0.0, 'percentage': 0.0}
                for t in thresholds}

    data_clean = data[~np.isnan(data)]
    clean_samples = len(data_clean)

    if clean_samples == 0:
        return {f'>{t}deg': {'count': 0, 'proportion': 0.0, 'percentage': 0.0}
                for t in thresholds}

    for threshold in thresholds:
        count = np.sum(data_clean > threshold)
        proportion = count / total_samples
        results[f'>{threshold}deg'] = {
            'count': int(count),
            'proportion': float(proportion),
            'percentage': float(proportion * 100)
        }

    return results


def angular_velocity(angles: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Calculate angular velocity from angles and timestamps"""
    if len(angles) < 2 or len(timestamps) < 2:
        return np.zeros_like(angles)

    velocities = np.zeros_like(angles)

    # Calculate velocity for interior points
    for i in range(1, len(angles) - 1):
        dt = timestamps[i + 1] - timestamps[i - 1]
        if dt > 0:
            velocities[i] = (angles[i + 1] - angles[i - 1]) / (2 * dt)

    # Handle boundaries
    if len(angles) > 1:
        velocities[0] = (angles[1] - angles[0]) / (timestamps[1] - timestamps[0]) if timestamps[1] > timestamps[
            0] else 0
        velocities[-1] = (angles[-1] - angles[-2]) / (timestamps[-1] - timestamps[-2]) if timestamps[-1] > timestamps[
            -2] else 0

    return velocities


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate DataFrame structure and content"""
    if df is None or df.empty:
        return False

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logging.getLogger('autoposturecv').warning(f"Missing columns: {missing_columns}")
        return False

    # Check for NaN values in required columns
    for col in required_columns:
        if col in df.columns and df[col].isna().all():
            logging.getLogger('autoposturecv').warning(f"Column {col} contains only NaN values")
            return False

    return True


def validate_video_file(video_path: str, max_size_gb: float = 2.0) -> bool:
    """Validate video file exists and is readable
    
    Args:
        video_path: Path to video file
        max_size_gb: Maximum file size in GB (default 2.0)
    
    Returns:
        True if valid, raises exception otherwise
    
    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video is too large or invalid format
    """
    from pathlib import Path
    
    video_file = Path(video_path)
    
    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Check file size
    file_size_gb = video_file.stat().st_size / (1024**3)
    if file_size_gb > max_size_gb:
        raise ValueError(f"Video file too large: {file_size_gb:.2f}GB (max {max_size_gb}GB)")
    
    # Validate video can be opened
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video file: {video_path}")
    
    # Check video has frames
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise ValueError(f"Video has no frames: {video_path}")
    
    cap.release()
    logging.getLogger('autoposturecv').info(f"Video validated: {frame_count} frames, {file_size_gb:.2f}GB")
    return True