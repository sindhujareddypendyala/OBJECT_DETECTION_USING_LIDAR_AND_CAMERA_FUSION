import os
import re
import yaml
import shutil
import random
import cv2
import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION & CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

IMG_W, IMG_H = 1280, 720          # Camera resolution
FX, FY       = 800.0, 800.0        # Camera focal length (pixels)
CX, CY       = IMG_W / 2, IMG_H / 2  # Camera optical center

MAX_RANGE    = 8.0                 # Max LiDAR distance to visualize/process
MIN_RANGE    = 0.05                # Min LiDAR distance
DBSCAN_EPS   = 0.25                # DBSCAN clustering radius (metres)
DBSCAN_MIN   = 4                   # DBSCAN min points per cluster

YOLO_CONF    = 0.25
YOLO_MODEL   = "yolov8n.pt"

# Real-world reference heights (metres) for monocular distance estimation
OBJ_HEIGHTS = {
    "Pedestrian": 1.75, "Car": 1.50, "Truck": 2.80, "Bus": 3.20,
    "Cyclist": 1.10, "Motorcycle": 1.20, "person": 1.75, "car": 1.50,
    "truck": 2.80, "bus": 3.20, "bicycle": 1.10, "motorbike": 1.20,
    "default": 1.0
}

# Alert zone thresholds (metres)
ZONE_CRITICAL = 1.5
ZONE_WARNING  = 3.0
ZONE_CAUTION  = 5.5

# Sci-Fi / Tactical BGR Color Palette
C = {
    "neon_green"  : (0, 255, 128),
    "neon_blue"   : (255, 200, 0),
    "neon_red"    : (0, 60, 255),
    "neon_orange" : (0, 165, 255),
    "neon_cyan"   : (255, 255, 0),
    "neon_magenta": (255, 0, 200),
    "neon_yellow" : (0, 230, 255),
    "white"       : (255, 255, 255),
    "dim"         : (120, 120, 120),
    "black"       : (0, 0, 0),
    "panel_bg"    : (10, 12, 18),
    "grid"        : (30, 40, 50),
}

CLASS_COLORS = {
    "Pedestrian"  : C["neon_green"],
    "Car"         : C["neon_orange"],
    "Truck"       : C["neon_red"],
    "Bus"         : C["neon_yellow"],
    "Cyclist"     : C["neon_cyan"],
    "Motorcycle"  : C["neon_magenta"],
    "person"      : C["neon_green"],
    "car"         : C["neon_orange"],
    "truck"       : C["neon_red"],
    "bus"         : C["neon_yellow"],
    "bicycle"     : C["neon_cyan"],
    "motorbike"   : C["neon_magenta"],
    "default"     : C["white"],
}

LIDAR_COLORS = {
    "Small Object"          : C["neon_cyan"],
    "Person / Pillar"       : C["neon_green"],
    "Vehicle"               : C["neon_orange"],
    "Wall / Large Structure": C["neon_red"],
}

# ══════════════════════════════════════════════════════════════════════════════
#  DRAWING AND UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def alpha_blend(dst, src, alpha):
    """Blend src image onto dst image with given alpha transparency."""
    return cv2.addWeighted(dst, 1 - alpha, src, alpha, 0)

def put_text(img, text, pos, scale=0.55, color=C["white"], thickness=1, shadow=True):
    """Draw text with optional black shadow/border for readability."""
    font = cv2.FONT_HERSHEY_DUPLEX
    if shadow:
        cv2.putText(img, text, (pos[0] + 1, pos[1] + 1),
                    font, scale, C["black"], thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)

def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=2, fill=False):
    """Draw a rounded rectangle, optionally filled with alpha transparency."""
    x1, y1 = pt1
    x2, y2 = pt2
    if fill:
        overlay = img.copy()
        cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for cx_, cy_ in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                         (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
            cv2.circle(overlay, (cx_, cy_), radius, color, -1)
        cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    for cx_, cy_ in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                     (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
        cv2.circle(img, (cx_, cy_), radius, color, thickness)

def distance_color(dist_m):
    """Returns BGR color ranging green -> yellow -> orange -> red based on distance."""
    if dist_m < ZONE_CRITICAL:
        return C["neon_red"]
    elif dist_m < ZONE_WARNING:
        return C["neon_orange"]
    elif dist_m < ZONE_CAUTION:
        return C["neon_yellow"]
    return C["neon_green"]

def estimate_distance(box_h_px, cls_name, box_y1=None, box_y2=None, img_h=720):
    """
    Estimate distance monocularly using camera focal length and reference height.
    Includes an adaptive close-up height heuristic to handle head-and-shoulder webcam frames.
    """
    h_real = OBJ_HEIGHTS.get(cls_name, OBJ_HEIGHTS["default"])
    
    # Adaptive heuristic for close-up truncated persons (webcam view)
    if cls_name in ["Pedestrian", "person"]:
        if box_y1 is not None and box_y2 is not None:
            # If the box spans close to the top edge (< 10% height) or bottom edge (> 90% height),
            # we are likely looking at a truncated head/shoulders or upper body view.
            is_close_up = (box_y1 < 0.10 * img_h) or (box_y2 > 0.90 * img_h)
            if is_close_up:
                # Use head-and-shoulders real height (~0.65m) instead of full stature (1.75m)
                h_real = 0.65
                
    if box_h_px < 5:
        return None
    dist = (FY * h_real) / box_h_px
    return round(min(dist, 30.0), 2)

def map_class_name(cls_name):
    """Maps YOLOv8 standard COCO class names to project classes."""
    name_map = {
        "person": "Pedestrian",
        "pedestrian": "Pedestrian",
        "car": "Car",
        "bicycle": "Cyclist",
        "cyclist": "Cyclist",
        "truck": "Truck",
        "bus": "Bus",
        "motorcycle": "Motorcycle",
        "motorbike": "Motorcycle",
        "sports ball": "Ball",
        "ball": "Ball",
        "airplane": "Vehicle",
        "aeroplane": "Vehicle",
        "boat": "Vehicle",
        "ship": "Vehicle"
    }
    cls_mapped = name_map.get(cls_name.lower(), cls_name)
    # Capitalize each word (e.g. 'traffic light' -> 'Traffic Light')
    return ' '.join(word.capitalize() for word in cls_mapped.split())

# ══════════════════════════════════════════════════════════════════════════════
#  DATASET VALIDATION & AUTO-CLEANING
# ══════════════════════════════════════════════════════════════════════════════

def validate_and_clean_dataset(dataset_dir="dataset"):
    """
    Validates dataset files. Removes unmatched images or label files,
    reporting a summary of matched pairs and deletion actions.
    """
    print(f"[INFO] Validating dataset folder: {dataset_dir}")
    if not os.path.exists(dataset_dir):
        print(f"[WARN] Dataset directory {dataset_dir} does not exist.")
        return False

    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.PNG', '.JPG', '.JPEG'}
    summary = {}

    for split in ["train", "val"]:
        img_dir = os.path.join(dataset_dir, "images", split)
        lbl_dir = os.path.join(dataset_dir, "labels", split)

        if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
            print(f"[WARN] Missing split directory: {img_dir} or {lbl_dir}")
            continue

        images = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir) if os.path.splitext(f)[1] in img_exts}
        labels = {os.path.splitext(f)[0]: f for f in os.listdir(lbl_dir) if os.path.splitext(f)[1] == '.txt'}

        matched = set(images.keys()).intersection(set(labels.keys()))
        unmatched_imgs = set(images.keys()) - matched
        unmatched_lbls = set(labels.keys()) - matched

        # Remove unmatched files
        removed_imgs = 0
        for name in unmatched_imgs:
            try:
                os.remove(os.path.join(img_dir, images[name]))
                removed_imgs += 1
            except Exception as e:
                print(f"[ERROR] Failed to delete unmatched image {images[name]}: {e}")

        removed_lbls = 0
        for name in unmatched_lbls:
            try:
                os.remove(os.path.join(lbl_dir, labels[name]))
                removed_lbls += 1
            except Exception as e:
                print(f"[ERROR] Failed to delete unmatched label {labels[name]}: {e}")

        summary[split] = {
            "matched": len(matched),
            "unmatched_images": len(unmatched_imgs),
            "unmatched_labels": len(unmatched_lbls),
            "removed_images": removed_imgs,
            "removed_labels": removed_lbls
        }

    # Print summary table
    print("\n" + "═"*60)
    print("               DATASET INTEGRITY AUDIT SUMMARY")
    print("═"*60)
    for split, stats in summary.items():
        print(f"Split: {split.upper()}")
        print(f"  ├─ Valid matched pairs: {stats['matched']}")
        print(f"  ├─ Unmatched images found/removed: {stats['unmatched_images']}/{stats['removed_images']}")
        print(f"  └─ Unmatched labels found/removed: {stats['unmatched_labels']}/{stats['removed_labels']}")
    print("═"*60 + "\n")
    return True

# ══════════════════════════════════════════════════════════════════════════════
#  DATASET STRUCTURAL AUTO-FIX
# ══════════════════════════════════════════════════════════════════════════════

def auto_fix_dataset(dataset_dir="dataset", classes=["Car", "Pedestrian", "Cyclist", "Truck", "Bus", "Motorcycle"]):
    """
    Scans the dataset folder structure. If incorrect:
      - Relocates images and labels to images/train, images/val, labels/train, labels/val.
      - Automatically splits matches 80/20 into train/val if unorganized.
      - Renames files containing spaces or special characters.
      - Generates a correct data.yaml.
    """
    img_train_dir = os.path.join(dataset_dir, "images", "train")
    img_val_dir = os.path.join(dataset_dir, "images", "val")
    lbl_train_dir = os.path.join(dataset_dir, "labels", "train")
    lbl_val_dir = os.path.join(dataset_dir, "labels", "val")

    # If already set up, write data.yaml and exit
    if all(os.path.exists(d) for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]):
        # Check if there are actually files inside
        n_train = len(os.listdir(img_train_dir)) if os.path.exists(img_train_dir) else 0
        n_val = len(os.listdir(img_val_dir)) if os.path.exists(img_val_dir) else 0
        if n_train > 0 and n_val > 0:
            print("[INFO] Dataset structure verified. Folder organization is correct.")
            generate_data_yaml(dataset_dir, classes)
            return True

    print("[WARN] Dataset structure is invalid or unorganized.")
    print("[EXPLANATION] YOLOv8 expects images/train, images/val, labels/train, and labels/val subfolders.")
    print("[ACTION] Scanning and re-organizing dataset files automatically...")

    # Create directories
    for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
        os.makedirs(d, exist_ok=True)

    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.PNG', '.JPG', '.JPEG'}
    all_images = []
    all_labels = []

    # Exclude standard output folders when searching to avoid loops
    protected_paths = [os.path.join(dataset_dir, "images"), os.path.join(dataset_dir, "labels")]

    for root, dirs, files in os.walk(dataset_dir):
        if any(root.startswith(p) for p in protected_paths):
            continue
        for file in files:
            path = os.path.join(root, file)
            ext = os.path.splitext(file)[1]
            if ext in img_exts:
                all_images.append(path)
            elif ext == '.txt':
                all_labels.append(path)

    # Match files by clean base names
    img_dict = {}
    for img_path in all_images:
        base = os.path.splitext(os.path.basename(img_path))[0]
        clean_base = re.sub(r'[^a-zA-Z0-9_-]', '_', base)
        img_dict[base] = {"path": img_path, "ext": os.path.splitext(img_path)[1], "clean": clean_base}

    lbl_dict = {}
    for lbl_path in all_labels:
        base = os.path.splitext(os.path.basename(lbl_path))[0]
        lbl_dict[base] = lbl_path

    # Form matches
    matches = []
    for base, info in img_dict.items():
        if base in lbl_dict:
            matches.append((info["path"], lbl_dict[base], info["clean"] + info["ext"], info["clean"] + ".txt"))

    if not matches:
        print("[WARN] No matching image-label pairs found in the directory.")
        return False

    # Shuffle and split 80/20
    random.seed(42)
    random.shuffle(matches)
    split_idx = int(len(matches) * 0.8)
    train_set = matches[:split_idx]
    val_set = matches[split_idx:]

    # Helper to move files
    def move_files(pairs, dest_img_d, dest_lbl_d):
        moved = 0
        for src_img, src_lbl, dest_img_name, dest_lbl_name in pairs:
            di = os.path.join(dest_img_d, dest_img_name)
            dl = os.path.join(dest_lbl_d, dest_lbl_name)
            if os.path.abspath(src_img) != os.path.abspath(di):
                shutil.move(src_img, di)
            if os.path.abspath(src_lbl) != os.path.abspath(dl):
                shutil.move(src_lbl, dl)
            moved += 1
        return moved

    t_moved = move_files(train_set, img_train_dir, lbl_train_dir)
    v_moved = move_files(val_set, img_val_dir, lbl_val_dir)

    print(f"[SUCCESS] Reorganized {t_moved} training and {v_moved} validation pairs.")
    generate_data_yaml(dataset_dir, classes)

    # Clean up empty parent directories
    for root, dirs, files in os.walk(dataset_dir, topdown=False):
        if any(root.startswith(p) for p in protected_paths) or root == dataset_dir:
            continue
        try:
            if not os.listdir(root):
                os.rmdir(root)
        except:
            pass

    return True

def generate_data_yaml(dataset_dir, classes):
    """Write data.yaml in the project directory."""
    abs_dataset_dir = os.path.abspath(dataset_dir)
    workspace_dir = os.path.dirname(abs_dataset_dir)
    
    # Path is stored in data.yaml with forward slashes for cross-platform compatibility
    yaml_data = {
        "path": abs_dataset_dir.replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(classes)}
    }
    
    yaml_path = os.path.join(workspace_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    print(f"[INFO] Generated data.yaml at: {yaml_path}")

# ══════════════════════════════════════════════════════════════════════════════
#  DUMMY DATASET GENERATOR (FOR IMMEDIATE RUNNABILITY)
# ══════════════════════════════════════════════════════════════════════════════

def create_dummy_dataset(dataset_dir="dataset"):
    """
    Generates a tiny dummy dataset with geometric shapes and YOLO labels,
    ensuring that the training and detection scripts can run without external data.
    """
    print("[INFO] Creating a synthetic dummy dataset for testing...")
    
    # Target directories
    for split in ["train", "val"]:
        os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)

    # Setup dummy parameters
    # Let's generate 5 train images and 2 validation images
    splits = {
        "train": 5,
        "val": 2
    }
    
    # Standard class names
    classes = ["Car", "Pedestrian", "Cyclist", "Truck", "Bus", "Motorcycle"]
    
    # We will generate images of 640x640 with simple shapes representing objects
    for split, count in splits.items():
        for i in range(count):
            img_name = f"dummy_{split}_{i}.jpg"
            lbl_name = f"dummy_{split}_{i}.txt"
            
            img_path = os.path.join(dataset_dir, "images", split, img_name)
            lbl_path = os.path.join(dataset_dir, "labels", split, lbl_name)
            
            # Skip if already exists
            if os.path.exists(img_path) and os.path.exists(lbl_path):
                continue
                
            # Create a black background image
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            # Add some futuristic grid lines
            for grid_x in range(0, 640, 40):
                cv2.line(img, (grid_x, 0), (grid_x, 640), (20, 20, 30), 1)
            for grid_y in range(0, 640, 40):
                cv2.line(img, (0, grid_y), (640, grid_y), (20, 20, 30), 1)
                
            labels_written = []
            
            # Place 1-3 random objects
            num_objs = random.randint(1, 3)
            for _ in range(num_objs):
                cls_idx = random.randint(0, len(classes) - 1)
                
                # Size parameters
                w = random.randint(80, 160)
                h = random.randint(80, 160)
                cx = random.randint(w, 640 - w)
                cy = random.randint(h, 640 - h)
                
                x1, y1 = cx - w // 2, cy - h // 2
                x2, y2 = cx + w // 2, cy + h // 2
                
                # BGR colors for classes
                color = (0, 165, 255) # Car (neon orange)
                if cls_idx == 1: color = (0, 255, 128) # Pedestrian (neon green)
                elif cls_idx == 2: color = (255, 255, 0) # Cyclist (neon cyan)
                elif cls_idx == 3: color = (0, 0, 255) # Truck (red)
                
                # Draw shape
                if cls_idx == 1:
                    # Pedestrian = Circle
                    cv2.circle(img, (cx, cy), w // 4, color, -1)
                else:
                    # Vehicles = Rectangles
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
                    
                # Bounding box coordinates normalized (YOLO Format)
                norm_cx = cx / 640.0
                norm_cy = cy / 640.0
                norm_w = w / 640.0
                norm_h = h / 640.0
                
                labels_written.append(f"{cls_idx} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}")
                
            # Save files
            cv2.imwrite(img_path, img)
            with open(lbl_path, "w") as f:
                f.write("\n".join(labels_written))
                
    print("[INFO] Synthetic dummy dataset generated successfully.")
    generate_data_yaml(dataset_dir, classes)
    return True

def create_mock_lidar_csv(csv_path="lidar_with_pose.csv"):
    """
    Generates a realistic mock lidar_with_pose.csv file for testing.
    It contains 100 scans. In each scan, we simulate:
      - Ground plane points (z = -0.6)
      - Wall points (forward range x = 5.0)
      - A central target cluster representing an object/person right in front of the sensor (x = 1.2m, y = 0.0m)
        which projects onto the center of the camera.
    """
    import pandas as pd
    import numpy as np
    import random
    import math
    
    print(f"[INFO] Generating mock LiDAR dataset: {csv_path}...")
    
    rows = []
    num_scans = 100
    
    for scan_id in range(num_scans):
        # We want to vary the distance of the central target slightly across scans to simulate breathing/slight movement
        target_dist = 1.1 + 0.2 * math.sin(scan_id * 0.15)
        
        # 1. Generate target cluster (representing a person in front of the webcam)
        # 45 points clustered around x = target_dist, y = 0.0, z = [-0.4 to 0.2]
        for _ in range(45):
            x = target_dist + random.gauss(0, 0.04)
            y = 0.0 + random.gauss(0, 0.06) # centered laterally (0.0 means center of screen)
            z = random.uniform(-0.4, 0.2)   # vertical height spread
            dist = math.sqrt(x**2 + y**2 + z**2)
            rows.append({
                "scan_id": scan_id,
                "point_x_local": x,
                "point_y_local": y,
                "point_z_local": z,
                "point_distance_m": dist
            })
            
        # 2. Generate ground points (horizontal plane)
        for _ in range(50):
            x = random.uniform(1.0, 7.0)
            y = random.uniform(-2.5, 2.5)
            z = -0.6 + random.gauss(0, 0.02)
            dist = math.sqrt(x**2 + y**2 + z**2)
            rows.append({
                "scan_id": scan_id,
                "point_x_local": x,
                "point_y_local": y,
                "point_z_local": z,
                "point_distance_m": dist
            })
            
        # 3. Generate wall points (vertical plane at front range)
        for _ in range(55):
            x = 6.0 + random.gauss(0, 0.1)
            y = random.uniform(-3.5, 3.5)
            z = random.uniform(-0.6, 1.2)
            dist = math.sqrt(x**2 + y**2 + z**2)
            rows.append({
                "scan_id": scan_id,
                "point_x_local": x,
                "point_y_local": y,
                "point_z_local": z,
                "point_distance_m": dist
            })
            
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"[SUCCESS] Mock LiDAR dataset created with {len(df)} points.")
    return True
