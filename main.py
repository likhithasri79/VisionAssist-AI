"""
Main entry point for Scene Narration System
"""

import argparse
import sys
from main_pipeline import MainPipeline
from config import Config


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Scene Narration System - Real-time object detection, pose estimation, and voice narration'
    )

    parser.add_argument('--camera', '-c', type=int, default=Config.CAMERA_INDEX,
                       help='Camera device index')
    parser.add_argument('--display', '-d', action='store_true', default=Config.DISPLAY_VIDEO,
                       help='Display video feed')
    parser.add_argument('--no-pose', action='store_true',
                       help='Disable pose detection')
    parser.add_argument('--confidence', type=float, default=Config.DETECTION_CONFIDENCE,
                       help='Detection confidence threshold')
    parser.add_argument('--pose-confidence', type=float, default=Config.POSE_CONFIDENCE,
                       help='Pose confidence threshold (separate from object detection)')
    parser.add_argument('--config', action='store_true',
                       help='Print configuration and exit')

    args = parser.parse_args()

    if args.config:
        print("=" * 60)
        print("Scene Narration System - Configuration")
        print("=" * 60)
        config_dict = Config.to_dict()
        for key, value in config_dict.items():
            print(f"{key}: {value}")
        print("=" * 60)
        return

    # Build configuration
    config = Config.to_dict()
    config['camera_index'] = args.camera
    config['display_video'] = args.display
    config['use_pose_detection'] = not args.no_pose
    config['detection_confidence'] = args.confidence
    config['pose_confidence'] = args.pose_confidence

    # Print welcome message
    print("=" * 60)
    print("Scene Narration System")
    print("=" * 60)
    print("Features:")
    print("  - Real-time object detection (YOLO)")
    print("  - Distance estimation")
    print("  - Human pose detection and action recognition")
    print("  - Object-action association")
    print("  - Natural language scene narration")
    print("  - Voice output (TTS)")
    print("  - Safety alerts")
    print("=" * 60)
    print()

    try:
        # Create and run pipeline
        pipeline = MainPipeline(config)
        pipeline.run()

    except KeyboardInterrupt:
        print("\nShutting down...")
        sys.exit(0)

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

