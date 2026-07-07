import os
import sys
import time
import math
import argparse
import collections
import cv2
import numpy as np
import pandas as pd
import math
import torch
from ultralytics import YOLO

# Import project utilities, lidar, fusion, and visualization modules
from utils import (
    IMG_W, IMG_H, YOLO_CONF, YOLO_MODEL, C, CLASS_COLORS,
    estimate_distance, map_class_name
)
from lidar import (
    lidar_preprocess, lidar_cluster, lidar_get_boxes,
    draw_point_cloud_on_frame
)
from fusion import match_clusters_to_detections
from visualization import (
    draw_detection_box, draw_scanline_overlay,
    draw_bev_panel, draw_info_panel, build_canvas,
    draw_lidar_on_frame, draw_alert_banner, get_alert_color_and_status
)

# ══════════════════════════════════════════════════════════════════════════════
#  MULTITHREADED WEBCAM CAPTURE
# ══════════════════════════════════════════════════════════════════════════════

from threading import Thread, Lock

class FPSThreadedCamera:
    """Decouples camera frame reading from main processing loop to optimize FPS."""
    def __init__(self, src=0, width=1280, height=720):
        # Handle string type webcam index (e.g. '0' -> 0)
        try:
            self.src = int(src)
        except ValueError:
            self.src = src
            
        self.stream = cv2.VideoCapture(self.src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.stream.set(cv2.CAP_PROP_FPS, 30)
        
        (self.grabbed, self.frame) = self.stream.read()
        self.started = False
        self.read_lock = Lock()

    def start(self):
        if self.started:
            return self
        self.started = True
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while self.started:
            (grabbed, frame) = self.stream.read()
            self.read_lock.acquire()
            self.grabbed = grabbed
            self.frame = frame
            self.read_lock.release()
            time.sleep(0.01) # Sleep slightly to avoid hogging CPU

    def read(self):
        self.read_lock.acquire()
        frame = self.frame.copy() if self.frame is not None else None
        grabbed = self.grabbed
        self.read_lock.release()
        return grabbed, frame

    def release(self):
        self.started = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=1.0)
        self.stream.release()

# ══════════════════════════════════════════════════════════════════════════════
#  SIMULATED VIDEO SOURCE (FALLBACK)
# ══════════════════════════════════════════════════════════════════════════════

def generate_mock_frame(frame_count):
    """Generates a dynamic mock video frame (geometric objects moving) when camera is missing."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # Draw dark cyber grid background
    for x in range(0, 1280, 80):
        cv2.line(img, (x, 0), (x, 720), (15, 20, 25), 1)
    for y in range(0, 720, 80):
        cv2.line(img, (0, y), (1280, y), (15, 20, 25), 1)

    # Simulated object 1: Car moving across the screen (left to right)
    car_x = int((frame_count * 5) % 1500) - 200
    car_y = 480
    if -150 < car_x < 1300:
        cv2.rectangle(img, (car_x, car_y), (car_x + 160, car_y + 110), (0, 165, 255), -1) # Orange Car
        cv2.circle(img, (car_x + 35, car_y + 110), 18, (80, 80, 80), -1)
        cv2.circle(img, (car_x + 125, car_y + 110), 18, (80, 80, 80), -1)
        
    # Simulated object 2: Pedestrian walking (right to left)
    ped_x = 1100 - int((frame_count * 2) % 1300)
    ped_y = 450
    if -50 < ped_x < 1300:
        cv2.circle(img, (ped_x, ped_y), 20, (0, 255, 128), -1) # Green Pedestrian
        cv2.line(img, (ped_x, ped_y + 20), (ped_x, ped_y + 70), (0, 255, 128), 5)
        # Moving legs
        leg_offset = int(math.sin(frame_count * 0.5) * 15)
        cv2.line(img, (ped_x, ped_y + 70), (ped_x - 10 + leg_offset, ped_y + 110), (0, 255, 128), 4)
        cv2.line(img, (ped_x, ped_y + 70), (ped_x + 10 - leg_offset, ped_y + 110), (0, 255, 128), 4)

    # Road lines
    cv2.line(img, (0, 600), (1280, 600), (100, 100, 100), 2)
    return img

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="LiDAR + Camera Fusion Real-Time Inference")
    parser.add_argument("--source", type=str, default="webcam", 
                        help="Source: 'webcam', path to video (e.g. video.mp4), or path to directory of images")
    parser.add_argument("--lidar", type=str, default="lidar_with_pose.csv", help="Path to LiDAR CSV file")
    parser.add_argument("--model", type=str, default="runs/train/weights/best.pt", help="Path to YOLOv8 weights (defaults to best.pt)")
    parser.add_argument("--conf", type=float, default=0.55, help="YOLO confidence threshold")
    parser.add_argument("--min-area", type=int, default=800, help="Minimum pixel area for detections (w * h)")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cpu', 'cuda', etc.)")
    parser.add_argument("--no-fusion", action="store_true", help="Disable LiDAR fusion, running camera-only mode")
    parser.add_argument("--record", type=str, default="", help="Path to save output video (e.g. output.mp4)")
    parser.add_argument("--frames", type=int, default=None, help="Limit number of frames to run (useful for testing)")
    args = parser.parse_args()

    print("[INFO] Starting real-time perception dashboard...")
    
    # ── 1. Load YOLOv8 Model ──────────────────────────────────────────────
    model_path = args.model
    if not os.path.exists(model_path):
        print(f"[INFO] Custom weights '{model_path}' not found. Falling back to pre-trained 'yolov8s.pt'...")
        model_path = "yolov8s.pt"

    device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Loading YOLO weights from: {model_path} on device: {device}")
    try:
        model = YOLO(model_path)
        print(f"[INFO] YOLO initialized. Active classes: {list(model.names.values())[:10]}...")
    except Exception as e:
        print(f"[FATAL] Failed to load YOLO: {e}")
        sys.exit(1)

    # ── 2. Load LiDAR CSV Data ───────────────────────────────────────────
    lidar_df = None
    scan_ids = []
    lidar_active = False
    
    if not args.no_fusion:
        # DO NOT automatically generate mock LiDAR datasets or call create_mock_lidar_csv in detect.py
        if os.path.exists(args.lidar):
            try:
                print(f"[INFO] Parsing LiDAR data from: {args.lidar}")
                lidar_df = pd.read_csv(args.lidar)
                scan_ids = sorted(lidar_df["scan_id"].unique())
                lidar_active = True
                print(f"[INFO] LiDAR database loaded: {len(lidar_df):,} points | {len(scan_ids)} scans detected.")
            except Exception as e:
                print(f"[ERROR] Failed to load LiDAR CSV: {e}")
        else:
            print(f"[INFO] LiDAR CSV file not found at: {args.lidar}")
            print(f"       Operating in Camera-Only mode.")
    else:
        print("[INFO] LiDAR Fusion manually disabled. Operating in Camera-Only mode.")

    # ── 3. Open Video Source ──────────────────────────────────────────────
    cap = None
    camera_thread = None
    image_files = []
    image_idx = 0
    source_type = "webcam" # webcam, video, images

    # Check source type and determine hardware index
    src_val = 0
    if args.source.isdigit():
        src_val = int(args.source)
    elif args.source.lower() == "webcam":
        src_val = 0

    if args.source.lower() in ["webcam", "0", "1", "2"] or args.source.isdigit():
        source_type = "webcam"
        print(f"[INFO] Initializing webcam capture: cap = cv2.VideoCapture({src_val})")
        camera_thread = FPSThreadedCamera(src=src_val, width=IMG_W, height=IMG_H)
        camera_thread.start()
        
        # Verify feed with retries (allow camera to warm up)
        print("[INFO] Waiting for webcam to warm up...")
        grabbed = False
        test_f = None
        for attempt in range(10):
            time.sleep(0.5)
            grabbed, test_f = camera_thread.read()
            if grabbed and test_f is not None:
                print(f"[INFO] Webcam initialized successfully on check #{attempt + 1}.")
                break
                
        if not grabbed or test_f is None:
            print(f"\n[FATAL ERROR] Webcam (hardware ID: {src_val}) failed to capture frames.")
            print("Please ensure your camera is connected and not in use by another application.")
            print("="*80 + "\n")
            camera_thread.release()
            sys.exit(1)
        else:
            source_type = "webcam"
    elif args.source.lower() == "simulated":
        source_type = "simulated"
        print("[INFO] Running in simulated virtual testbed mode.")
    elif os.path.isdir(args.source):
        source_type = "images"
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = sorted([
            os.path.join(args.source, f) for f in os.listdir(args.source)
            if os.path.splitext(f)[1].lower() in valid_exts
        ])
        print(f"[INFO] Directory source loaded: {len(image_files)} image frames found.")
        if not image_files:
            print("[WARN] Directory is empty. Falling back to simulated video source.")
            source_type = "simulated"
    else:
        # Video file
        source_type = "video"
        print(f"[INFO] Opening video file source: {args.source}")
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            print(f"[WARN] Cannot open video file. Falling back to simulated video source.")
            source_type = "simulated"

    # ── 4. Setup Video Recorder ──────────────────────────────────────────
    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        canvas_shape = (IMG_W + 320, IMG_H)
        writer = cv2.VideoWriter(args.record, fourcc, 25, canvas_shape)
        print(f"[INFO] Recording sessions saved to: {args.record}")

    # ── 5. Run FPS & Timing Buffers ───────────────────────────────────────
    fps_buffer = collections.deque(maxlen=30)
    t_prev = time.time()
    frame_count = 0

    # Tracking, class majority voting, and distance smoothing buffers
    track_history = {}  # track_id -> deque of (timestamp, distance)
    class_history = {}  # track_id -> deque of class labels
    track_frame_count = collections.defaultdict(int)  # track_id -> frame count
    last_beep_time = 0.0

    print("\n" + "="*50)
    print("        Autonomous Fusion Perception Operating")
    print("        Controls: [Q] Quit   [S] Save Frame Screenshot")
    print("="*50 + "\n")

    # ── 6. Frame Loop ─────────────────────────────────────────────────────
    try:
        while True:
            # Check frame limit if specified
            if args.frames is not None and frame_count >= args.frames:
                print(f"[INFO] Frame limit of {args.frames} reached. Shutting down loop...")
                break

            # A. Fetch Frame
            if source_type == "webcam" and camera_thread is not None:
                ret, frame = camera_thread.read()
                if not ret:
                    continue
            elif source_type == "video" and cap is not None:
                ret, frame = cap.read()
                if not ret:
                    print("[INFO] Video file playback completed. Exiting.")
                    break
            elif source_type == "images":
                if image_idx >= len(image_files):
                    print("[INFO] All folder images processed. Exiting.")
                    break
                img_path = image_files[image_idx]
                frame = cv2.imread(img_path)
                image_idx += 1
                if frame is None:
                    continue
            else:
                # Simulated virtual environment
                frame = generate_mock_frame(frame_count)
                time.sleep(0.03) # Limit to ~30 FPS

            frame = cv2.resize(frame, (IMG_W, IMG_H))
            frame_count += 1

            # B. FPS Calculation
            t_now = time.time()
            fps_buffer.append(1.0 / max(t_now - t_prev, 1e-6))
            t_prev = t_now
            fps = float(np.mean(fps_buffer))

            # C. Run YOLOv8 Tracking with correct NMS thresholds (Requirement 2 & 5)
            t_inf_start = time.time()
            results = model.track(frame, conf=args.conf, iou=0.45, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            inf_time_ms = (time.time() - t_inf_start) * 1000.0

            # Parse bounding boxes
            yolo_dets = []
            has_tracks = results.boxes is not None and results.boxes.id is not None
            track_ids = results.boxes.id.int().tolist() if has_tracks else [None] * len(results.boxes)
            target_classes = {"Car", "Pedestrian", "Cyclist", "Truck", "Bus", "Motorcycle", "Vehicle"}

            for idx, box in enumerate(results.boxes):
                cls_id = int(box.cls[0])
                lbl_raw = model.names[cls_id]
                lbl = map_class_name(lbl_raw)
                
                # 1. Restrict detections to road objects only (Requirement 1)
                if lbl not in target_classes:
                    continue
                    
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_w = x2 - x1
                box_h = y2 - y1

                # 2. Ignore detections smaller than configurable pixel area (Requirement 4)
                if (box_w * box_h) < args.min_area:
                    continue

                # 3. Ignore objects way outside the driving lane to focus on roadway (Requirement 4)
                cx = (x1 + x2) / 2
                if cx < 0.12 * IMG_W or cx > 0.88 * IMG_W:
                    continue

                track_id = track_ids[idx]

                # 4. Smooth labels using majority voting over consecutive frames (Requirement 6 & 7)
                if track_id is not None:
                    if track_id not in class_history:
                        class_history[track_id] = collections.deque(maxlen=15)
                    class_history[track_id].append(lbl)
                    
                    from collections import Counter
                    lbl = Counter(class_history[track_id]).most_common(1)[0][0]

                # 5. Ignore unstable detections that appear for only one frame (Requirement 1)
                if track_id is not None:
                    track_frame_count[track_id] += 1
                    if track_frame_count[track_id] < 2:
                        continue

                dist = estimate_distance(box_h, lbl, box_y1=y1, box_y2=y2, img_h=IMG_H)

                yolo_dets.append({
                    "class": lbl,
                    "conf": round(conf, 2),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "dist": dist,
                    "dist_src": "Mono",
                    "track_id": track_id
                })

            # D. Load and Fuse LiDAR Frame (Requirement 12)
            lidar_boxes = []
            scan_df = None
            
            if lidar_active and scan_ids:
                curr_source_name = image_files[image_idx - 1] if source_type == "images" else str(frame_count)
                base_name = os.path.splitext(os.path.basename(curr_source_name))[0]
                digits = re.findall(r'\d+', base_name) if 're' in sys.modules else []
                
                if digits:
                    s_id = int(digits[-1])
                    if s_id not in scan_ids:
                        s_id = scan_ids[frame_count % len(scan_ids)]
                else:
                    s_id = scan_ids[frame_count % len(scan_ids)]
                
                scan_df = lidar_df[lidar_df["scan_id"] == s_id]
                scan_df = lidar_preprocess(scan_df)
                scan_df = lidar_cluster(scan_df)
                lidar_boxes = lidar_get_boxes(scan_df)

                # Renders raw point cloud
                frame = draw_point_cloud_on_frame(frame, scan_df)
                # Renders cluster boundary rectangles
                frame = draw_lidar_on_frame(frame, lidar_boxes)

                # Fuse distance overrides (prefers LiDAR)
                yolo_dets = match_clusters_to_detections(yolo_dets, lidar_boxes, scan_df)
            else:
                lidar_boxes = []

            # E. Distance Smoothing, Speed, and TTC Calculations (Requirement 9 & 13)
            t_now_sec = time.time()
            for det in yolo_dets:
                track_id = det["track_id"]
                raw_dist = det["dist"]
                
                if raw_dist is not None and track_id is not None:
                    if track_id not in track_history:
                        track_history[track_id] = collections.deque(maxlen=10)
                        
                    track_history[track_id].append((t_now_sec, raw_dist))
                    
                    # 1. Moving average distance smoothing
                    history = track_history[track_id]
                    smoothed_dist = sum(d for t, d in history) / len(history)
                    det["dist"] = round(smoothed_dist, 2)
                    
                    # 2. Relative speed & Time-to-Collision (TTC)
                    if len(history) >= 3:
                        t_old, d_old = history[0]
                        t_new, d_new = history[-1]
                        dt = t_new - t_old
                        if dt > 0.05:
                            speed = (d_old - d_new) / dt
                            det["speed"] = speed
                            
                            if speed > 0.1:  # Only if closing in
                                ttc = d_new / speed
                                det["ttc"] = round(ttc, 2)
                            else:
                                det["ttc"] = None
                        else:
                            det["speed"] = None
                            det["ttc"] = None
                    else:
                        det["speed"] = None
                        det["ttc"] = None
                else:
                    det["speed"] = None
                    det["ttc"] = None

            # F. Danger Detection, Warning Banner, and Beep Alert (Requirement 7, 8, & 10)
            closest_det = min(yolo_dets, key=lambda d: d.get("dist") or 99.0) if yolo_dets else None
            alert_text = None
            alert_level = "SAFE"
            trigger_beep = False
            
            if closest_det:
                d_val = closest_det.get("dist")
                if d_val is not None:
                    _, alert_level = get_alert_color_and_status(d_val)
                    
                    # Check if object is in center lane
                    cx = (closest_det["x1"] + closest_det["x2"]) / 2
                    in_center = (0.33 * IMG_W <= cx <= 0.67 * IMG_W)
                    
                    # Set large alert banner text
                    if d_val < 1.5 and in_center:
                        alert_text = "⚠ STOP IMMEDIATELY"
                    elif d_val < 3.0 and in_center:
                        alert_text = "⚠ COLLISION RISK"
                    elif d_val < 4.0:
                        if closest_det["class"] == "Pedestrian":
                            alert_text = "⚠ PEDESTRIAN AHEAD"
                        else:
                            alert_text = "⚠ VEHICLE TOO CLOSE"
                            
                    # Beep if object is in center lane and distance < 2m
                    if d_val < 2.0 and in_center:
                        trigger_beep = True

            # Trigger beeper in a background thread to prevent GUI lag
            if trigger_beep and (time.time() - last_beep_time > 2.0):
                last_beep_time = time.time()
                try:
                    import winsound
                    from threading import Thread
                    Thread(target=lambda: winsound.Beep(1000, 150), daemon=True).start()
                except Exception:
                    print('\a', end='', flush=True)

            # Draw alert banner on frame
            if alert_text:
                draw_alert_banner(frame, alert_text, alert_level)

            # G. Draw Bounding Boxes (Highlight closest)
            for det in yolo_dets:
                draw_detection_box(frame, det, is_closest=(det == closest_det))

            # H. Scanlines Overlay
            frame = draw_scanline_overlay(frame)

            # I. Compose Dashboard Panels
            bev = draw_bev_panel(lidar_boxes, yolo_dets, fps)
            info_panel = draw_info_panel(yolo_dets, fps, frame_count, lidar_active, inf_time_ms)

            # Stitch components into 1600x720 window
            canvas = build_canvas(frame, bev, info_panel, yolo_dets)

            # H. Write to Output Video
            if writer:
                writer.write(canvas)

            # I. Render Display Window
            cv2.imshow("Real-Time LiDAR & Camera Fusion Dashboard", canvas)

            # J. Print Logging Stats on Terminal (Requirement 13)
            print(f"[INFO] Frame: #{frame_count:<5} | Detections: {len(yolo_dets):<2} | "
                  f"YOLO Latency: {inf_time_ms:>5.1f}ms | System: {fps:>4.1f} FPS | "
                  f"Fusion Mode: {'LiDAR+Camera' if (lidar_active and not args.no_fusion) else 'Camera-Only'}")

            # K. Keyboard Handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[INFO] Terminating session. Closing dashboards...")
                break
            elif key == ord("s"):
                snap_name = f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(snap_name, canvas)
                print(f"[SNAPSHOT] Current composition saved to: {snap_name}")

    except KeyboardInterrupt:
        print("[INFO] Session interrupted by user.")
        
    finally:
        # ── 7. Release Resources ──────────────────────────────────────────
        if camera_thread is not None:
            camera_thread.release()
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print("[INFO] System shutdown complete.")

if __name__ == "__main__":
    import re # Ensure re is imported for digit checking
    main()
