"""
Evaluate YOLOv8 object detection mAP (mean Average Precision).
Run: python evaluate_map.py

Uses COCO val subset (coco8.yaml or coco128.yaml) - Ultralytics downloads automatically.
For full COCO val metrics, use coco.yaml if you have the dataset.
"""

from ultralytics import YOLO

def evaluate_detection():
    """Evaluate YOLOv26 detection model and print mAP metrics."""
    print("Loading YOLO2n...")
    model = YOLO("yolo26n.pt")

    # coco8 = 8 images (quick), coco128 = 128 images (better estimate)
    # For full COCO: use data="coco.yaml" (requires COCO dataset)
    print("Running validation on COCO val subset...")
    metrics = model.val(data="coco128.yaml", verbose=True)

    # mAP metrics
    map50 = metrics.box.map50  # mAP @ IoU 0.5
    map = metrics.box.map      # mAP @ IoU 0.5:0.95
    maps = metrics.box.maps    # mAP per class

    print("\n" + "=" * 50)
    print("OBJECT DETECTION mAP RESULTS (YOLOv8n)")
    print("=" * 50)
    print(f"  mAP50:      {map50:.4f}  (mAP at IoU 0.5)")
    print(f"  mAP50-95:   {map:.4f}  (mAP at IoU 0.5:0.95)")
    print("=" * 50)

    return {"mAP50": map50, "mAP50-95": map}


def evaluate_pose():
    """Evaluate YOLOv26-pose model (optional)."""
    print("\nLoading YOLOv26n-pose...")
    model = YOLO("yolov26n-pose.pt")
    print("Running pose validation...")
    metrics = model.val(data="coco8-pose.yaml", verbose=True)

    map50 = metrics.box.map50
    map = metrics.box.map

    print("\n" + "=" * 50)
    print("POSE ESTIMATION mAP RESULTS (YOLOv8n-pose)")
    print("=" * 50)
    print(f"  mAP50:      {map50:.4f}")
    print(f"  mAP50-95:   {map:.4f}")
    if hasattr(metrics, "pose") and metrics.pose:
        print(f"  Pose mAP:   {metrics.pose.map:.4f}")
    print("=" * 50)

    return {"mAP50": map50, "mAP50-95": map}


if __name__ == "__main__":
    det_metrics = evaluate_detection()
    try:
        pose_metrics = evaluate_pose()
    except Exception as e:
        print(f"\nPose evaluation skipped: {e}")
        pose_metrics = None

    # Summary for paper/document
    print("\n--- For your research paper ---")
    print(f"Object Detection (YOLOv26n): mAP50 = {det_metrics['mAP50']:.2%}, mAP50-95 = {det_metrics['mAP50-95']:.2%}")
    if pose_metrics:
        print(f"Pose (YOLOv8n-pose):      mAP50 = {pose_metrics['mAP50']:.2%}, mAP50-95 = {pose_metrics['mAP50-95']:.2%}")
