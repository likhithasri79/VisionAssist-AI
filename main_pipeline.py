"""
Main processing pipeline that coordinates all components
"""

import cv2
import numpy as np
import time
from typing import Dict

from ocr_reader import OCRReader
from camera_capture import CameraCapture
from object_detector import ObjectDetector
from pose_analyzer import PoseAnalyzer
from scene_narrator import SceneNarrator
from tts_engine import TTSEngine
from user_controls import UserControls
from blip_captioner import BLIPCaptioner

class MainPipeline:
    """Main pipeline coordinating all components."""

    def __init__(self, config: Dict):
        self.config = config

        print("Initializing Scene Narration System...")

        # Camera
        self.camera = CameraCapture(
            camera_index=config["camera_index"],
            width=config["camera_width"],
            height=config["camera_height"]
        )

        # Object detector
        self.object_detector = ObjectDetector(
            model_path=config["yolo_model"],
            confidence=config["detection_confidence"],
            camera_fov=config["camera_fov"],
            frame_height=config["camera_height"]
        )

        # Pose analyzer
        self.pose_analyzer = None
        if config.get("use_pose_detection", True):
            try:
                self.pose_analyzer = PoseAnalyzer(
                    model_path=config["pose_model"],
                    confidence=config.get("pose_confidence", config["detection_confidence"]),
                    visibility_threshold=config.get("pose_visibility_threshold", 0.20),
                    motion_threshold_px=config.get("pose_motion_threshold_px", 8.0),
                    min_bbox_height_px=config.get("pose_min_bbox_height", 80.0)
                )
                print("Pose detection enabled")
            except Exception as e:
                print(f"Warning: Could not initialize pose detection: {e}")
                self.pose_analyzer = None

        # Scene narrator
        self.scene_narrator = SceneNarrator(
            narration_interval=config["narration_interval"],
            repeat_suppression=2.5,
            max_objects=2,
            action_cooldown=2.0
        )

        # TTS engine
        self.tts_engine = TTSEngine(
            rate=config["tts_rate"],
            volume=config["tts_volume"]
        )

        # User controls
        self.user_controls = UserControls()
        self.user_controls.set_callbacks(
            on_start=self._on_start,
            on_pause=self._on_pause,
            on_mute=self.tts_engine.mute,
            on_unmute=self.tts_engine.unmute
        )

        # OCR Reader (EasyOCR)
        self.ocr_reader = None
        if config.get("ocr_enabled", True):
            try:
                self.ocr_reader = OCRReader(
                    lang=config.get("ocr_lang", ["en"]),
                    interval=config.get("ocr_interval", 2.0),
                    crop_ratio=config.get("ocr_center_crop", 0.6),
                    conf_thres=config.get("ocr_conf_thres", 0.5),
                )
                print("OCR module loaded (Press 'o' to toggle)")
            except Exception as e:
                print(f"Warning: OCR init failed: {e}")
                self.ocr_reader = None
        # BLIP Captioner
        self.blip_captioner = None
        if config.get("blip_enabled", True):
            try:
                self.blip_captioner = BLIPCaptioner(
                    interval=config.get("blip_interval", 3.0)
                )
                print("BLIP captioning loaded (Press 'b' to toggle)")
            except Exception as e:
                print(f"Warning: BLIP init failed: {e}")
                self.blip_captioner = None

        # Performance
        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()

        print("System initialized successfully!")

    def _on_start(self):
        pass

    def _on_pause(self):
        self.tts_engine.stop()

    def process_frame(self, frame: np.ndarray) -> Dict:
        start_time = time.time()

        detections = self.object_detector.detect(frame)

        poses = []
        if self.pose_analyzer:
            poses = self.pose_analyzer.detect_poses(frame)

        output_text = None
        mode = "scene"

        # OCR mode priority
        if self.user_controls.is_ocr_enabled() and self.ocr_reader:
            mode = "ocr"
            try:
                text = self.ocr_reader.extract_text(frame)
                if text:
                    output_text = f"Text says: {text}"
                    self.tts_engine.speak(output_text, priority="high")
            except Exception as e:
                print(f"[OCR] Runtime crash: {type(e).__name__}: {e}")
                self.tts_engine.speak("OCR failed. Switching back to narration.", priority="high")
                self.user_controls.toggle_ocr()
                mode = "scene"
        # âœ… BLIP caption mode (second priority)
        elif self.user_controls.is_blip_enabled() and self.blip_captioner:
            mode = "blip"
            caption = self.blip_captioner.generate_caption(frame)
            if caption:
                output_text = f"Scene: {caption}"
                self.tts_engine.speak(output_text, priority="high")
        # narration mode
        elif self.user_controls.is_narration_enabled():
            output_text = self.scene_narrator.generate_narration(detections, poses)
            if output_text:
                has_danger = any(d.get("safety_level") == "danger" for d in detections)
                priority = "high" if has_danger else "normal"
                self.tts_engine.speak(output_text, priority=priority)

        # FPS
        self.frame_count += 1
        if self.frame_count % 30 == 0:
            now = time.time()
            elapsed = now - self.last_fps_time
            self.fps = 30 / elapsed if elapsed > 0 else 0
            self.last_fps_time = now

        processing_time = time.time() - start_time

        return {
            "detections": detections,
            "poses": poses,
            "output_text": output_text,
            "mode": mode,
            "processing_time": processing_time,
            "fps": self.fps,
            "frame_count": self.frame_count,
        }

    def draw_results(self, frame: np.ndarray, results: Dict):
        detections = results.get("detections", [])
        poses = results.get("poses", [])

        # object boxes
        if self.config.get("show_bbox", True):
            for det in detections:
                x1, y1, x2, y2 = det["bbox"].astype(int)
                cname = det["class_name"]
                conf = det["confidence"]
                dist = det.get("distance", 0)
                safety = det.get("safety_level", "safe")

                if safety == "danger":
                    color = (0, 0, 255)
                elif safety == "warning":
                    color = (0, 165, 255)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label = f"{cname} {conf:.2f}"
                if self.config.get("show_distance", True):
                    label += f" {dist}m"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # pose boxes
        for pose in poses:
            bbox = pose["bbox"].astype(int)
            action = pose.get("action", "unknown")
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 0, 0), 2)
            cv2.putText(frame, f"{action}", (bbox[0], bbox[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        # HUD
        ocr_state = "ON" if self.user_controls.is_ocr_enabled() else "OFF"
        status_text = [
            f"FPS: {results['fps']:.1f}",
            f"Detections: {len(detections)}",
            f"Mode: {results.get('mode', 'scene')}",
            f"OCR: {ocr_state}",
            f"Voice: {'ON' if not self.tts_engine.muted else 'MUTED'}",
        ]

        y = 30
        for t in status_text:
            cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 25

        out = results.get("output_text")
        if out:
            cv2.putText(frame, out[:70], (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    def run(self):
        if not self.camera.open():
            raise RuntimeError(f"Could not open camera {self.config['camera_index']}")

        print("Camera opened. Starting processing...")
        print("Controls:")
        print("  's' - Start/Pause narration")
        print("  'm' - Mute/Unmute voice")
        print("  'o' - Toggle OCR text reading")
        print("  'q' - Quit")

        time.sleep(0.5)

        try:
            while True:
                ret, frame = self.camera.read()
                if not ret:
                    time.sleep(0.1)
                    continue

                results = self.process_frame(frame)

                if self.config.get("display_video", False):
                    self.draw_results(frame, results)
                    cv2.imshow("Scene Narration System", frame)

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    elif key == ord("s"):
                        self.user_controls.toggle_narration()
                        self.tts_engine.speak(
                            "Narration enabled" if self.user_controls.is_narration_enabled() else "Narration paused",
                            priority="high"
                        )

                    elif key == ord("m"):
                        if self.tts_engine.muted:
                            self.tts_engine.unmute()
                            self.tts_engine.speak("Voice on", priority="high")
                        else:
                            self.tts_engine.mute()

                    elif key == ord("o"):
                        self.user_controls.toggle_ocr()

                        # clear narration backlog when switching modes
                        self.tts_engine.stop()

                        if self.user_controls.is_ocr_enabled():
                            self.tts_engine.speak("OCR mode enabled", priority="high")
                        else:
                            self.tts_engine.speak("OCR mode disabled", priority="high")
                    elif key == ord("b"):
                        self.user_controls.toggle_blip()
                        self.tts_engine.stop()
                        if self.user_controls.is_blip_enabled():
                            self.tts_engine.speak("Caption mode enabled", priority="high")
                        else:
                            self.tts_engine.speak("Caption mode disabled", priority="high")

                # log
                if self.frame_count % 30 == 0:
                    preview = (results.get("output_text") or "None")[:60]
                    print(f"FPS: {results['fps']:.1f} | Mode: {results['mode']} | Output: {preview}")

        except KeyboardInterrupt:
            print("\nStopping...")

        finally:
            self.camera.release()
            self.tts_engine.stop()

            # only call shutdown if it exists (your earlier error)
            if hasattr(self.tts_engine, "shutdown"):
                self.tts_engine.shutdown()

            if self.config.get("display_video", False):
                cv2.destroyAllWindows()
            print("System stopped.")

