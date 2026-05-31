"""
Configuration file for Scene Narration System
"""

import os
from pathlib import Path


class Config:
    """Configuration settings for the system."""
    
    # Camera settings
    CAMERA_INDEX = int(os.getenv('CAMERA_INDEX', '0'))
    CAMERA_WIDTH = int(os.getenv('CAMERA_WIDTH', '640'))
    CAMERA_HEIGHT = int(os.getenv('CAMERA_HEIGHT', '480'))
    FPS = int(os.getenv('FPS', '30'))
    
    # YOLO model settings
    YOLO_MODEL = os.getenv('YOLO_MODEL', 'yolo11n.pt')
    DETECTION_CONFIDENCE = float(os.getenv('DETECTION_CONFIDENCE', '0.5'))
    
    # Distance estimation
    CAMERA_FOV = float(os.getenv('CAMERA_FOV', '60'))  # degrees
    REFERENCE_OBJECT_HEIGHT = float(os.getenv('REFERENCE_OBJECT_HEIGHT', '1.7'))  # meters (average person height)
    
    # Distance thresholds (meters)
    SAFE_DISTANCE = float(os.getenv('SAFE_DISTANCE', '3.0'))
    WARNING_DISTANCE = float(os.getenv('WARNING_DISTANCE', '1.5'))
    DANGER_DISTANCE = float(os.getenv('DANGER_DISTANCE', '0.5'))
    
    # Pose detection
    POSE_MODEL = os.getenv('POSE_MODEL', 'yolo11n-pose.pt')
    USE_POSE_DETECTION = os.getenv('USE_POSE_DETECTION', 'true').lower() == 'true'
    POSE_CONFIDENCE = float(os.getenv('POSE_CONFIDENCE', '0.30'))
    POSE_VISIBILITY_THRESHOLD = float(os.getenv('POSE_VISIBILITY_THRESHOLD', '0.20'))
    POSE_MOTION_THRESHOLD_PX = float(os.getenv('POSE_MOTION_THRESHOLD_PX', '8.0'))
    POSE_MIN_BBOX_HEIGHT = float(os.getenv('POSE_MIN_BBOX_HEIGHT', '80.0'))
    
    # TTS settings
    TTS_ENGINE = os.getenv('TTS_ENGINE', 'pyttsx3')  # 'pyttsx3' or 'gtts'
    TTS_RATE = int(os.getenv('TTS_RATE', '150'))
    TTS_VOLUME = float(os.getenv('TTS_VOLUME', '0.9'))
    
    # Narration settings
    NARRATION_INTERVAL = float(os.getenv('NARRATION_INTERVAL', '1.0'))  # seconds
    REPEAT_SUPPRESSION = float(os.getenv('REPEAT_SUPPRESSION', '3.0'))  # seconds
    
    # Alert settings
    ENABLE_ALERTS = os.getenv('ENABLE_ALERTS', 'true').lower() == 'true'
    ALERT_PRIORITY_THRESHOLD = float(os.getenv('ALERT_PRIORITY_THRESHOLD', '0.7'))
    
    # Display settings
    DISPLAY_VIDEO = os.getenv('DISPLAY_VIDEO', 'false').lower() == 'true'
    SHOW_BBOX = os.getenv('SHOW_BBOX', 'true').lower() == 'true'
    SHOW_DISTANCE = os.getenv('SHOW_DISTANCE', 'true').lower() == 'true'
    
    # User controls
    VOICE_CONTROL = os.getenv('VOICE_CONTROL', 'false').lower() == 'true'
    
    OCR_ENABLED = True
    OCR_LANG = "en"          # PaddleOCR uses "en", not "eng"
    OCR_INTERVAL = 2.0
    OCR_CENTER_CROP = 1.0

    @classmethod
    def to_dict(cls):
        """Convert config to dictionary."""
        return {
            'camera_index': cls.CAMERA_INDEX,
            'camera_width': cls.CAMERA_WIDTH,
            'camera_height': cls.CAMERA_HEIGHT,
            'fps': cls.FPS,
            'yolo_model': cls.YOLO_MODEL,
            'detection_confidence': cls.DETECTION_CONFIDENCE,
            'camera_fov': cls.CAMERA_FOV,
            'reference_object_height': cls.REFERENCE_OBJECT_HEIGHT,
            'safe_distance': cls.SAFE_DISTANCE,
            'warning_distance': cls.WARNING_DISTANCE,
            'danger_distance': cls.DANGER_DISTANCE,
            'pose_model': cls.POSE_MODEL,
            'use_pose_detection': cls.USE_POSE_DETECTION,
            'pose_confidence': cls.POSE_CONFIDENCE,
            'pose_visibility_threshold': cls.POSE_VISIBILITY_THRESHOLD,
            'pose_motion_threshold_px': cls.POSE_MOTION_THRESHOLD_PX,
            'pose_min_bbox_height': cls.POSE_MIN_BBOX_HEIGHT,
            'tts_engine': cls.TTS_ENGINE,
            'tts_rate': cls.TTS_RATE,
            'tts_volume': cls.TTS_VOLUME,
            'narration_interval': cls.NARRATION_INTERVAL,
            'repeat_suppression': cls.REPEAT_SUPPRESSION,
            'enable_alerts': cls.ENABLE_ALERTS,
            'alert_priority_threshold': cls.ALERT_PRIORITY_THRESHOLD,
            'display_video': cls.DISPLAY_VIDEO,
            'show_bbox': cls.SHOW_BBOX,
            'show_distance': cls.SHOW_DISTANCE,
            'voice_control': cls.VOICE_CONTROL,
            'ocr_enabled': True,
            'ocr_langs': ['en'],
            'ocr_interval': 2.5,
            'ocr_center_crop': 0.6,
            'ocr_conf_thresh': 0.4,
            'ocr_gpu': False,



        }

