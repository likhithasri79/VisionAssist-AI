"""
Real-time object detection using YOLO with distance estimation
"""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple
import time


class ObjectDetector:
    """YOLO-based object detection with distance estimation."""
    
    # COCO class names (80 classes)
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]
    
    # Object height estimates (meters) for distance calculation
    OBJECT_HEIGHTS = {
        'person': 1.7,
        'bicycle': 1.0,
        'car': 1.5,
        'motorcycle': 1.2,
        'bus': 3.0,
        'truck': 3.5,
        'chair': 0.9,
        'bottle': 0.25,
        'cup': 0.15,
        'dog': 0.5,
        'cat': 0.3,
        'traffic light': 3.0,
        'stop sign': 2.5,
    }
    
    def __init__(self, model_path: str = 'yolo11n.pt', confidence: float = 0.5,
                 camera_fov: float = 60, frame_height: int = 480):
        """
        Initialize object detector.
        
        Args:
            model_path: Path to YOLO model
            confidence: Detection confidence threshold
            camera_fov: Camera field of view in degrees
            frame_height: Frame height in pixels
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.camera_fov = camera_fov
        self.frame_height = frame_height
        
        # Calculate focal length approximation
        self.focal_length = (frame_height / 2) / np.tan(np.radians(camera_fov / 2))
        
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in frame and estimate distances.
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of detection dictionaries with bounding boxes, labels, confidence, and distance
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        
        detections = []
        frame_height_px = frame.shape[0]
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Extract detection info
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                class_name = self.COCO_CLASSES[class_id] if class_id < len(self.COCO_CLASSES) else f"class_{class_id}"
                
                # Calculate bounding box properties
                x1, y1, x2, y2 = bbox
                width_px = x2 - x1
                height_px = y2 - y1
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                # Estimate distance using object height
                distance = self._estimate_distance(class_name, height_px, frame_height_px)
                
                # Determine safety level
                safety_level = self._get_safety_level(distance)
                
                detection = {
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': bbox,
                    'center': (center_x, center_y),
                    'size': (width_px, height_px),
                    'distance': distance,
                    'safety_level': safety_level,
                    'timestamp': time.time(),
                    'frame_width': frame.shape[1],
                    'frame_height': frame.shape[0]
                }
                
                detections.append(detection)
        
        return detections
    
    def _estimate_distance(self, class_name: str, height_px: float, frame_height_px: int) -> float:
        """
        Estimate distance to object using monocular depth estimation.
        
        Args:
            class_name: Object class name
            height_px: Object height in pixels
            frame_height_px: Frame height in pixels
            
        Returns:
            Estimated distance in meters
        """
        # Get known object height
        object_height_m = self.OBJECT_HEIGHTS.get(class_name, 1.0)  # Default 1m
        
        if height_px <= 0:
            return 10.0  # Default far distance
        
        # Distance = (focal_length * real_height) / pixel_height
        # Simplified: distance = (frame_height * real_height) / (height_px * scale_factor)
        # Using approximation based on camera FOV
        distance = (self.focal_length * object_height_m) / height_px
        
        # Clamp to reasonable range
        distance = max(0.1, min(distance, 50.0))
        
        return round(distance, 2)
    
    def _get_safety_level(self, distance: float) -> str:
        """
        Determine safety level based on distance.
        
        Args:
            distance: Distance in meters
            
        Returns:
            Safety level: 'safe', 'warning', or 'danger'
        """
        from config import Config
        
        if distance < Config.DANGER_DISTANCE:
            return 'danger'
        elif distance < Config.WARNING_DISTANCE:
            return 'warning'
        else:
            return 'safe'