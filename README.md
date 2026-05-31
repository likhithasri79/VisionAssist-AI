# Scene Narration System

A comprehensive real-time scene understanding and narration system that combines object detection, pose estimation, distance measurement, and natural language generation to provide audio descriptions of the environment.

## Features

### 1. Real-Time Camera Input

- Live video capture from webcam/mobile camera
- Continuous frame processing pipeline
- Configurable resolution and FPS

### 2. Real-Time Object Detection (YOLO)

- Detects 80 COCO classes including:
  - People, vehicles (car, bus, bicycle, motorcycle)
  - Furniture (chair, couch, bed, table)
  - Objects (bottle, phone, laptop, etc.)
  - Animals (dog, cat, horse, etc.)
  - Traffic signs and lights
- Displays bounding boxes, labels, and confidence scores

### 3. Distance Estimation (Monocular)

- Estimates distance to detected objects using monocular depth estimation
- Shows distance in meters/centimeters
- Distance-based safety warnings:
  - **Safe**: Object is far (>3m)
  - **Warning**: Object is close (1.5-3m)
  - **Danger**: Object is very close (<1.5m)

### 4. Human Detection + Pose Estimation

- Detects persons using YOLO-pose
- Identifies 17 body keypoints (COCO pose format)
- Classifies actions:
  - Standing
  - Sitting
  - Walking
  - Raising hand
  - Falling
  - Lying

### 5. Action Recognition

- Converts pose keypoints into human actions
- Rule-based action classification
- Real-time action detection

### 6. Object-Action Association

- Combines object detection + pose into natural sentences:
  - "A person is sitting on a chair"
  - "A person is standing near a bottle"
  - "A person is using a phone"
- Contextual scene understanding

### 7. Scene Narration Generator

- Converts detections into natural English sentences
- Low-latency text generation
- Examples:
  - "A person is standing near a chair"
  - "Bottle detected at 1.2 meters"
  - "Warning: chair very close at 0.5 meters"

### 8. Text-to-Speech (Voice Output)

- Offline TTS using pyttsx3
- Queue-based speech management
- Prevents continuous speaking (narration repetition control)

### 9. Important Alert System

- Safety layer with priority alerts:
  - "Warning: [object] very close" for danger zone
  - "Caution: [object] nearby" for warning zone
- Vehicle detection alerts
- Obstacle proximity warnings

### 10. User Controls / Modes

- **Start/Pause narration**: Toggle processing on/off
- **Mute/Unmute voice**: Control audio output
- **Distance threshold**: Adjust warning distances
- Keyboard controls:
  - `s` - Start/Pause narration
  - `m` - Mute/Unmute voice
  - `q` - Quit
  - `d` - Decrease distance threshold
  - `D` - Increase distance threshold

## Installation

### Prerequisites

- Python 3.8 or higher
- Webcam or camera device
- CUDA-capable GPU (optional, for faster processing)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the System

```bash
python main.py
```

### Step 3: With Display (for debugging)

```bash
python main.py --display
```

## Usage

### Basic Usage

```bash
# Run with default settings
python main.py

# Run with video display
python main.py --display

# Disable pose detection (faster)
python main.py --no-pose

# Adjust detection confidence
python main.py --confidence 0.6

# Use different camera
python main.py --camera 1
```

### Configuration

Edit `config.py` or use environment variables:

```python
# Camera settings
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Distance thresholds (meters)
SAFE_DISTANCE = 3.0
WARNING_DISTANCE = 1.5
DANGER_DISTANCE = 0.5

# Narration settings
NARRATION_INTERVAL = 2.0  # seconds between narrations
REPEAT_SUPPRESSION = 3.0  # seconds to suppress repeats
```

## Project Structure

```
.
├── main.py                 # Main entry point
├── config.py               # Configuration settings
├── camera_capture.py       # Camera input module
├── object_detector.py      # YOLO object detection + distance
├── pose_analyzer.py        # Pose detection + action recognition
├── scene_narrator.py       # Scene narration generator
├── tts_engine.py           # Text-to-speech engine
├── user_controls.py        # User controls and modes
├── main_pipeline.py        # Main processing pipeline
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## How It Works

1. **Camera Capture**: Continuously captures frames from camera
2. **Object Detection**: YOLO detects objects and estimates distances
3. **Pose Detection**: YOLO-pose detects human poses and actions
4. **Scene Understanding**: Associates objects with actions
5. **Narration Generation**: Creates natural language descriptions
6. **Voice Output**: Converts text to speech
7. **Safety Alerts**: Generates warnings for dangerous situations

## Performance

- **FPS**: 20-30 FPS (depending on hardware)
- **Latency**: <1 second for narration
- **Accuracy**: High accuracy for common objects and poses

## Troubleshooting

### Camera Not Working

- Check camera permissions
- Try different camera index: `python main.py --camera 1`
- Verify camera is not being used by another application

### Model Download Issues

- Models download automatically on first run
- Ensure internet connection for first-time downloads
- YOLOv8 models: ~6MB (nano) to ~50MB (large)

### TTS Not Working

- On Linux: `sudo apt-get install espeak`
- On Windows: Ensure SAPI5 voices are available
- Check system audio settings

## Future Enhancements

- [ ] GPS integration for location context
- [ ] Mobile app version
- [ ] Multi-language support
- [ ] Custom model training
- [ ] Voice command input
- [ ] Cloud-based processing option

## License

This project is designed for assistive technology and research purposes.

## Acknowledgments

- YOLOv8 by Ultralytics
- COCO Dataset by Microsoft
- OpenCV community

---

**Scene Narration System** - Making the world more accessible through AI-powered scene understanding.
