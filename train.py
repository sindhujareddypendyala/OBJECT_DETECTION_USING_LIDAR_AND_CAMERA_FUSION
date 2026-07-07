import os
import sys
import shutil
import argparse
import torch
from ultralytics import YOLO

# Import dataset helper functions from utils
from utils import (
    validate_and_clean_dataset,
    auto_fix_dataset,
    create_dummy_dataset,
    map_class_name
)

# Import drawing components for post-training validation inference
import cv2
from visualization import draw_detection_box, draw_scanline_overlay, draw_bev_panel, draw_info_panel, build_canvas
from lidar import simulate_lidar_from_yolo

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Training Pipeline for LiDAR-Camera Fusion")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (low default for 8GB RAM laptops)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution size for training")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (0 avoids Windows multiprocessing lag)")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, or GPU index like 0)")
    parser.add_argument("--dataset", type=str, default="dataset", help="Dataset directory path")
    args = parser.parse_args()

    print("[INFO] Starting LiDAR-Camera Fusion Training pipeline...")

    # 1. Dataset Checking and Structural Fixing
    # If the dataset directory doesn't exist or is empty, generate synthetic dummy data
    dataset_exists = os.path.exists(args.dataset)
    dataset_empty = not os.listdir(args.dataset) if dataset_exists else True
    
    if dataset_empty:
        print("[WARN] Dataset directory is missing or empty.")
        create_dummy_dataset(args.dataset)
    else:
        # Reorganize folder structure if it is flat or incorrect
        auto_fix_dataset(args.dataset)

    # 2. Match Validation & Deletion
    # Report and clean up any unmatched image/label files
    validate_and_clean_dataset(args.dataset)

    # 3. Locate data.yaml
    # Check both project root and dataset directory
    data_yaml_path = os.path.abspath("data.yaml")
    if not os.path.exists(data_yaml_path):
        data_yaml_path = os.path.abspath(os.path.join(args.dataset, "data.yaml"))

    if not os.path.exists(data_yaml_path):
        print(f"[FATAL] Cannot locate data.yaml. Training aborted.")
        sys.exit(1)

    print(f"[INFO] Dataset YAML verified: {data_yaml_path}")

    # 4. Device Setup
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"[INFO] Running training on device: {device}")

    # 5. Initialize YOLOv8 Model
    print("[INFO] Initializing pre-trained YOLOv8 nano backbone...")
    model = YOLO("yolov8n.pt")

    # 6. Execute Training
    print(f"[INFO] Commencing training for {args.epochs} epochs...")
    actual_save_dir = None
    try:
        model.train(
            data=data_yaml_path,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            workers=args.workers,
            device=device,
            project="runs",
            name="train",
            exist_ok=True
        )
        if hasattr(model, 'trainer') and model.trainer is not None:
            actual_save_dir = str(model.trainer.save_dir)
    except Exception as e:
        print(f"[ERROR] YOLOv8 training failed: {e}")
        sys.exit(1)

    # 7. Post-Training Directory Normalization
    dest_dir = os.path.abspath(os.path.join("runs", "train"))
    
    # If save_dir wasn't set or doesn't exist, search for any folder named 'train' inside 'runs'
    if not actual_save_dir or not os.path.exists(actual_save_dir):
        for root, dirs, files in os.walk("runs"):
            # We want to find a folder named 'train' that is not our target dest_dir
            if os.path.basename(root) == "train" and os.path.abspath(root) != dest_dir:
                actual_save_dir = root
                break

    if actual_save_dir and os.path.exists(actual_save_dir):
        actual_save_dir = os.path.abspath(actual_save_dir)
        if actual_save_dir != dest_dir:
            print(f"[INFO] Re-routing training outputs from {actual_save_dir} to {dest_dir}...")
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)
            os.makedirs(os.path.dirname(dest_dir), exist_ok=True)
            shutil.move(actual_save_dir, dest_dir)
            
            # Clean up empty parent folders recursively
            parent = os.path.dirname(actual_save_dir)
            for _ in range(3):
                if os.path.exists(parent) and parent != os.path.abspath("runs") and not os.listdir(parent):
                    try:
                        os.rmdir(parent)
                    except:
                        pass
                    parent = os.path.dirname(parent)

    # Verify key outputs exist
    print("\n" + "="*50)
    print("             TRAINING COMPLETION REPORT")
    print("="*50)
    print(f"Destination folder: {os.path.abspath(dest_dir)}")
    for file in ["weights/best.pt", "weights/last.pt", "confusion_matrix.png", "results.png"]:
        path = os.path.join(dest_dir, file)
        status = "FOUND" if os.path.exists(path) else "NOT FOUND"
        print(f"  ├─ {file:<25}: {status}")
    print("="*50 + "\n")

    # 8. Post-Training Validation Inference
    best_weights = os.path.join(dest_dir, "weights", "best.pt")
    if not os.path.exists(best_weights):
        print("[WARN] Trained weights not found. Skipping validation inference.")
        return

    print("[INFO] Loading trained model for validation inference...")
    val_model = YOLO(best_weights)

    val_img_dir = os.path.join(args.dataset, "images", "val")
    val_out_dir = os.path.join(dest_dir, "val_inference")
    os.makedirs(val_out_dir, exist_ok=True)

    if not os.path.exists(val_img_dir) or not os.listdir(val_img_dir):
        print("[WARN] No validation images available for post-training inference.")
        return

    val_images = [f for f in os.listdir(val_img_dir) if os.path.splitext(f)[1].lower() in ['.jpg', '.jpeg', '.png']]
    print(f"[INFO] Running validation inference on {len(val_images)} images...")

    for img_file in val_images:
        img_path = os.path.join(val_img_dir, img_file)
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        h_orig, w_orig = frame.shape[:2]
        frame_resized = cv2.resize(frame, (1280, 720))

        # Run inference
        results = val_model(frame_resized, conf=0.25, verbose=False)[0]
        yolo_dets = []
        
        for box in results.boxes:
            cls_id = int(box.cls[0])
            lbl_raw = val_model.names[cls_id]
            lbl = map_class_name(lbl_raw)
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            box_h = y2 - y1
            from utils import estimate_distance
            dist = estimate_distance(box_h, lbl, box_y1=y1, box_y2=y2, img_h=720)

            yolo_dets.append({
                "class": lbl,
                "conf": round(conf, 2),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "dist": dist,
                "dist_src": "Mono"
            })

        # Draw HUD overlays
        for det in yolo_dets:
            draw_detection_box(frame_resized, det)

        # Apply scanlines
        frame_resized = draw_scanline_overlay(frame_resized)

        # Generate side panels with simulated LiDAR
        mock_lidar_boxes = simulate_lidar_from_yolo(yolo_dets, frame_resized.shape)
        bev = draw_bev_panel(mock_lidar_boxes, yolo_dets, 30.0)
        info_panel = draw_info_panel(yolo_dets, 30.0, 1, False, 15.0)

        # Build final 1600x720 canvas
        canvas = build_canvas(frame_resized, bev, info_panel, yolo_dets)

        # Save to output folder
        out_path = os.path.join(val_out_dir, f"val_inf_{img_file}")
        cv2.imwrite(out_path, canvas)

    print(f"[SUCCESS] Validation inference frames saved in: {os.path.abspath(val_out_dir)}")

if __name__ == "__main__":
    main()
