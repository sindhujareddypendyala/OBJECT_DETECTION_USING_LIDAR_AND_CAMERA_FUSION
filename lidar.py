import os, sys, time, math, argparse, collections
import cv2
import numpy as np

# ── Try importing optional heavy deps ────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_OK = True
except ImportError:
    YOLO_OK = False
    print("[WARN] ultralytics not installed — YOLO disabled. Run: pip install ultralytics")

try:
    import pandas as pd
    from sklearn.cluster import DBSCAN
    LIDAR_OK = True
except ImportError:
    LIDAR_OK = False
    print("[WARN] pandas/sklearn not installed — LiDAR CSV disabled.")


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

IMG_W, IMG_H = 1280, 720          # display / capture resolution
FX, FY       = 800.0, 800.0      # camera focal length (pixels)
CX, CY       = IMG_W / 2, IMG_H / 2  # principal point

MAX_RANGE    = 8.0
MIN_RANGE    = 0.05
DBSCAN_EPS   = 0.25
DBSCAN_MIN   = 4

YOLO_CONF    = 0.40
YOLO_MODEL   = "yolov8n.pt"

# Real-world reference heights (metres) for monocular distance estimation
OBJ_HEIGHTS = {
    "person": 1.75, "car": 1.50, "truck": 2.80, "bus": 3.20,
    "bicycle": 1.10, "motorbike": 1.20, "motorcycle": 1.20,
    "dog": 0.55, "cat": 0.30,
    "chair": 0.90, "bottle": 0.25, "cell phone": 0.15,
    "laptop": 0.30, "backpack": 0.60, "handbag": 0.35,
    "suitcase": 0.70, "umbrella": 1.00,
    "default": 1.0,
}

# Alert zone thresholds (metres)
ZONE_CRITICAL = 1.5
ZONE_WARNING  = 3.0
ZONE_CAUTION  = 5.5

# ── Colour palette (BGR) ─────────────────────────────────────────────────────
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
    "person"    : C["neon_green"],
    "car"       : C["neon_orange"],
    "truck"     : C["neon_red"],
    "bus"       : C["neon_yellow"],
    "bicycle"   : C["neon_cyan"],
    "motorbike" : C["neon_magenta"],
    "motorcycle": C["neon_magenta"],
    "dog"       : C["neon_blue"],
    "cat"       : C["neon_blue"],
    "default"   : C["white"],
}

LIDAR_COLORS = {
    "Small Object"          : C["neon_cyan"],
    "Person / Pillar"       : C["neon_green"],
    "Vehicle"               : C["neon_orange"],
    "Wall / Large Structure": C["neon_red"],
}


# ══════════════════════════════════════════════════════════════════════════════
#  UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def alpha_blend(dst, src, alpha):
    """Blend src onto dst with given alpha."""
    return cv2.addWeighted(dst, 1 - alpha, src, alpha, 0)

def put_text(img, text, pos, scale=0.55, color=C["white"],
             thickness=1, shadow=True):
    font = cv2.FONT_HERSHEY_DUPLEX
    if shadow:
        cv2.putText(img, text, (pos[0] + 1, pos[1] + 1),
                    font, scale, C["black"], thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)

def draw_rounded_rect(img, pt1, pt2, color, radius=8, thickness=2, fill=False):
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
    """Returns BGR color from green → yellow → red based on distance."""
    if dist_m < ZONE_CRITICAL:
        return C["neon_red"]
    elif dist_m < ZONE_WARNING:
        return C["neon_orange"]
    elif dist_m < ZONE_CAUTION:
        return C["neon_yellow"]
    return C["neon_green"]

def estimate_distance(box_h_px, cls_name):
    """Monocular distance estimate: D = f * H_real / h_pixels"""
    h_real = OBJ_HEIGHTS.get(cls_name, OBJ_HEIGHTS["default"])
    if box_h_px < 5:
        return None
    dist = (FY * h_real) / box_h_px
    return round(min(dist, 30.0), 2)


# ══════════════════════════════════════════════════════════════════════════════
#  LiDAR PIPELINE (when CSV is available)
# ══════════════════════════════════════════════════════════════════════════════

def lidar_preprocess(scan_df):
    mask = ((scan_df["point_distance_m"] >= MIN_RANGE) &
            (scan_df["point_distance_m"] <= MAX_RANGE))
    return scan_df[mask].copy()

def lidar_cluster(scan_df):
    pts = scan_df[["point_x_local", "point_y_local"]].values
    if len(pts) < DBSCAN_MIN:
        scan_df = scan_df.copy()
        scan_df["cluster_id"] = -1
        return scan_df
    labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN).fit_predict(pts)
    scan_df = scan_df.copy()
    scan_df["cluster_id"] = labels
    return scan_df

def lidar_get_boxes(scan_df):
    boxes = []
    for cid, grp in scan_df.groupby("cluster_id"):
        if cid == -1:
            continue
        xs, ys = grp["point_x_local"].values, grp["point_y_local"].values
        xmn, xmx = xs.min(), xs.max()
        ymn, ymx = ys.min(), ys.max()
        cx_ = (xmn + xmx) / 2
        cy_ = (ymn + ymx) / 2
        # BUG FIX: was cx_*2 + cy_*2 (multiply), now cx_**2 + cy_**2 (square)
        dist = round(float(math.sqrt(cx_ ** 2 + cy_ ** 2)), 2)
        boxes.append({
            "id"    : int(cid),
            "cx"    : cx_,
            "cy"    : cy_,
            "width" : max(xmx - xmn, 0.05),
            "height": max(ymx - ymn, 0.05),
            "n_pts" : len(grp),
            "x_min" : xmn,
            "y_min" : ymn,
            "dist"  : dist,
        })
    return boxes

def classify_lidar(box):
    size = max(box["width"], box["height"])
    if size < 0.3:   return "Small Object"
    elif size < 0.8: return "Person / Pillar"
    elif size < 2.0: return "Vehicle"
    else:            return "Wall / Large Structure"

def lidar_to_pixel(lx, ly, lz=0.0):
    """Project LiDAR point (forward=lx, left=ly, up=lz) to image pixel."""
    xc, yc, zc = ly, -lz, lx   # camera frame: x=right, y=down, z=forward
    if zc <= 0.1:
        return None, None
    u = int(FX * xc / zc + CX)
    v = int(FY * yc / zc + CY)
    if 0 <= u < IMG_W and 0 <= v < IMG_H:
        return u, v
    return None, None


# ══════════════════════════════════════════════════════════════════════════════
#  SIMULATED LiDAR  (when no CSV — generates synthetic scan for demo)
# ══════════════════════════════════════════════════════════════════════════════

def simulate_lidar_from_yolo(yolo_dets, frame_shape):
    """
    Generate synthetic LiDAR-style boxes around detected YOLO objects.
    Gives a realistic BEV + point-cloud feel without physical hardware.
    """
    h, w = frame_shape[:2]
    boxes = []
    for i, det in enumerate(yolo_dets):
        dist = det.get("dist", 3.0) or 3.0
        # Map image x-position to LiDAR Y (lateral)
        img_cx  = (det["x1"] + det["x2"]) / 2
        img_frac = (img_cx / w) - 0.5      # -0.5 … +0.5
        lateral  = img_frac * dist * 0.8   # rough lateral offset
        size     = OBJ_HEIGHTS.get(det["class"], OBJ_HEIGHTS["default"]) * 0.6
        half_w   = size / 2
        half_h   = size * 0.6 / 2
        # BUG FIX: added x_min, y_min, width, height keys required by
        # classify_lidar() and draw_lidar_on_frame()
        boxes.append({
            "id"    : i,
            "cx"    : dist,
            "cy"    : lateral,
            "width" : size,
            "height": size * 0.6,
            "n_pts" : 12,
            "x_min" : dist - half_w,
            "y_min" : lateral - half_h,
            "dist"  : round(dist, 2),
            "cls"   : det["class"],
        })
    return boxes


# ══════════════════════════════════════════════════════════════════════════════
#  DRAWING — HUD ELEMENTS
# ══════════════════════════════════════════════════════════════════════════════

def draw_scanline_overlay(frame):
    """Subtle CRT scanline effect for sci-fi aesthetic."""
    overlay = np.zeros_like(frame)
    for y in range(0, IMG_H, 4):
        overlay[y, :] = (0, 0, 0)
    return cv2.addWeighted(frame, 0.92, overlay, 0.08, 0)

def draw_corner_brackets(img, x1, y1, x2, y2, color, length=18, thickness=2):
    """Draw corner brackets instead of full rectangle — tactical HUD style."""
    pts = [
        # Top-left
        ((x1, y1 + length), (x1, y1), (x1 + length, y1)),
        # Top-right
        ((x2 - length, y1), (x2, y1), (x2, y1 + length)),
        # Bottom-left
        ((x1, y2 - length), (x1, y2), (x1 + length, y2)),
        # Bottom-right
        ((x2 - length, y2), (x2, y2), (x2, y2 - length)),
    ]
    for p in pts:
        cv2.polylines(img, [np.array(p)], False, color, thickness, cv2.LINE_AA)

def draw_distance_bar(img, x, y, dist_m, max_dist=10.0, width=80, height=6):
    """Horizontal distance fill-bar."""
    ratio  = min(dist_m / max_dist, 1.0)
    col    = distance_color(dist_m)
    cv2.rectangle(img, (x, y), (x + width, y + height), C["dim"], 1)
    fill_w = int(ratio * width)
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + height), col, -1)

def draw_detection_box(img, det):
    """Draw one YOLO detection with full HUD treatment."""
    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
    cls  = det["class"]
    conf = det["conf"]
    dist = det.get("dist")
    col  = CLASS_COLORS.get(cls, CLASS_COLORS["default"])

    # Distance-based alert pulse (flicker for critical objects)
    if dist and dist < ZONE_CRITICAL:
        pulse = int(abs(math.sin(time.time() * 6)) * 255)
        col   = (0, pulse // 3, pulse)

    # Main corner bracket
    draw_corner_brackets(img, x1, y1, x2, y2, col, length=20, thickness=2)

    # Thin inner glow rect
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 1)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)

    # Label pill
    label_parts = [f"{cls.upper()}"]
    if conf:
        label_parts.append(f"{conf:.0%}")
    if dist:
        label_parts.append(f"{dist:.1f}m")
    label = "  ".join(label_parts)

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.48
    (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
    pad  = 5
    lx1  = x1
    ly1  = max(0, y1 - th - pad * 2 - 2)
    lx2  = x1 + tw + pad * 2 + 4
    ly2  = y1

    overlay2 = img.copy()
    cv2.rectangle(overlay2, (lx1, ly1), (lx2, ly2), col, -1)
    cv2.addWeighted(overlay2, 0.75, img, 0.25, 0, img)
    cv2.rectangle(img, (lx1, ly1), (lx2, ly2), col, 1)

    put_text(img, label, (lx1 + pad, ly2 - pad), scale=scale,
             color=C["black"], thickness=1, shadow=False)

    # Distance bar below box
    if dist:
        draw_distance_bar(img, x1, y2 + 3, dist,
                          width=min(x2 - x1, 100), height=4)

    # Crosshair at object centre
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.drawMarker(img, (mx, my), col, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

def draw_lidar_on_frame(frame, boxes):
    """Project LiDAR clusters onto camera frame."""
    out = frame
    for box in boxes:
        lbl = classify_lidar(box)
        col = LIDAR_COLORS.get(lbl, C["white"])
        corners = [
            (box["x_min"],               box["y_min"]),
            (box["x_min"] + box["width"], box["y_min"]),
            (box["x_min"] + box["width"], box["y_min"] + box["height"]),
            (box["x_min"],               box["y_min"] + box["height"]),
        ]
        px_pts = [lidar_to_pixel(lx, ly) for lx, ly in corners]
        px_pts = [(u, v) for u, v in px_pts if u is not None]
        if len(px_pts) >= 2:
            us = [p[0] for p in px_pts]
            vs = [p[1] for p in px_pts]
            u1, u2 = min(us), max(us)
            v1, v2 = min(vs), max(vs)
            overlay = out.copy()
            cv2.rectangle(overlay, (u1, v1), (u2, v2), col, -1)
            cv2.addWeighted(overlay, 0.08, out, 0.92, 0, out)
            cv2.rectangle(out, (u1, v1), (u2, v2), col, 1)
            tag = f"[L] {box['dist']}m"
            put_text(out, tag, (u1 + 2, v1 - 4), scale=0.38, color=col)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  BEV RADAR PANEL  (Bird's Eye View — side panel)
# ══════════════════════════════════════════════════════════════════════════════

BEV_W, BEV_H = 320, 320

def draw_bev_panel(boxes, yolo_dets, fps):
    """Render Bird's Eye View radar panel."""
    bev = np.full((BEV_H, BEV_W, 3), C["panel_bg"], dtype=np.uint8)

    scale = (BEV_W * 0.42) / MAX_RANGE
    ox, oy = BEV_W // 2, BEV_H - 30   # robot at bottom-centre

    # Grid rings
    for r_m in [2, 4, 6, 8]:
        r_px = int(r_m * scale)
        cv2.circle(bev, (ox, oy), r_px, C["grid"], 1, cv2.LINE_AA)
        put_text(bev, f"{r_m}m", (ox + r_px + 2, oy - 4),
                 scale=0.3, color=C["dim"], shadow=False)

    # FOV cone (~60° horizontal)
    angle_half = 35
    for ang in [-angle_half, angle_half]:
        rad = math.radians(90 + ang)
        ex  = int(ox + MAX_RANGE * scale * math.cos(rad))
        ey  = int(oy - MAX_RANGE * scale * math.sin(rad))
        cv2.line(bev, (ox, oy), (ex, ey), C["grid"], 1, cv2.LINE_AA)

    # Alert-zone arcs
    for r_m, col in [(ZONE_CRITICAL, C["neon_red"]),
                     (ZONE_WARNING,  C["neon_orange"]),
                     (ZONE_CAUTION,  C["neon_yellow"])]:
        r_px = int(r_m * scale)
        overlay = bev.copy()
        cv2.ellipse(overlay, (ox, oy), (r_px, r_px), 0,
                    180 + angle_half, 360 - angle_half, col, -1)
        cv2.addWeighted(overlay, 0.04, bev, 0.96, 0, bev)
        cv2.ellipse(bev, (ox, oy), (r_px, r_px), 0,
                    180 + angle_half, 360 - angle_half, col, 1, cv2.LINE_AA)

    # LiDAR cluster blobs
    for box in boxes:
        lbl = classify_lidar(box)
        col = LIDAR_COLORS.get(lbl, C["white"])
        bx  = int(ox + box["cy"] * scale)
        by  = int(oy - box["cx"] * scale)
        if 0 <= bx < BEV_W and 0 <= by < BEV_H:
            r_dot = max(4, int(min(box["width"], box["height"]) * scale / 2))
            overlay = bev.copy()
            cv2.circle(overlay, (bx, by), r_dot, col, -1)
            cv2.addWeighted(overlay, 0.5, bev, 0.5, 0, bev)
            cv2.circle(bev, (bx, by), r_dot, col, 1, cv2.LINE_AA)
            put_text(bev, f"{box['dist']}m", (bx + r_dot + 1, by + 4),
                     scale=0.30, color=col, shadow=False)
            col_faded = tuple(c // 3 for c in col)
            cv2.line(bev, (ox, oy), (bx, by), col_faded, 1, cv2.LINE_AA)

    # Robot icon (triangle)
    tri = np.array([(ox, oy - 14), (ox - 8, oy + 6), (ox + 8, oy + 6)], np.int32)
    cv2.fillPoly(bev, [tri], C["neon_cyan"])
    cv2.polylines(bev, [tri], True, C["white"], 1, cv2.LINE_AA)

    # Panel title + FPS
    put_text(bev, "BEV RADAR", (8, 18), scale=0.50,
             color=C["neon_cyan"], thickness=1)
    put_text(bev, f"{fps:.0f} FPS", (BEV_W - 68, 18), scale=0.45,
             color=C["neon_green"], thickness=1)

    cv2.rectangle(bev, (0, 0), (BEV_W - 1, BEV_H - 1), C["neon_cyan"], 1)
    return bev


# ══════════════════════════════════════════════════════════════════════════════
#  INFO PANEL  (right side stats)
# ══════════════════════════════════════════════════════════════════════════════

INFO_W, INFO_H = 320, 360

def draw_info_panel(dets, fps, frame_count, lidar_mode):
    panel = np.full((INFO_H, INFO_W, 3), C["panel_bg"], dtype=np.uint8)

    # Header
    cv2.rectangle(panel, (0, 0), (INFO_W, 30), (15, 25, 35), -1)
    put_text(panel, "OBJECT DETECTION", (8, 20), scale=0.52,
             color=C["neon_cyan"], thickness=1)

    mode_txt = "LIDAR+CAM" if lidar_mode else "CAM ONLY"
    mode_col = C["neon_green"] if lidar_mode else C["neon_orange"]
    cv2.rectangle(panel, (INFO_W - 90, 4), (INFO_W - 4, 26), mode_col, 1)
    put_text(panel, mode_txt, (INFO_W - 86, 20), scale=0.38,
             color=mode_col, shadow=False)

    cv2.line(panel, (0, 32), (INFO_W, 32), C["grid"], 1)

    y = 50
    stats = [
        ("DETECTIONS", str(len(dets)),     C["neon_yellow"]),
        ("FRAME",      f"#{frame_count}",  C["dim"]),
        ("FPS",        f"{fps:.1f}",
         C["neon_green"] if fps >= 20 else C["neon_orange"]),
    ]
    for label, val, col in stats:
        put_text(panel, label, (8, y),      scale=0.34, color=C["dim"], shadow=False)
        put_text(panel, val,   (8, y + 16), scale=0.52, color=col, thickness=1)
        y += 40

    cv2.line(panel, (0, y + 4), (INFO_W, y + 4), C["grid"], 1)
    y += 16

    put_text(panel, "DETECTED OBJECTS", (8, y), scale=0.38,
             color=C["dim"], shadow=False)
    y += 18

    # Sort by distance (closest first)
    sorted_dets = sorted(dets, key=lambda d: d.get("dist") or 99)

    # BUG FIX: replaced sorted_dets.index(det) (O(n²)) with enumerate
    for row_idx, det in enumerate(sorted_dets[:7]):
        dist = det.get("dist")
        cls  = det["class"]
        conf = det["conf"]
        col  = CLASS_COLORS.get(cls, C["white"])

        if dist:
            zone_col = distance_color(dist)
            icon     = "!! " if dist < ZONE_CRITICAL else \
                       "•  " if dist < ZONE_WARNING else "   "
        else:
            zone_col = C["dim"]
            icon     = "   "

        row_bg = (18, 28, 22) if row_idx % 2 == 0 else C["panel_bg"]
        cv2.rectangle(panel, (0, y - 2), (INFO_W, y + 28), row_bg, -1)

        # Colour swatch
        cv2.rectangle(panel, (4, y + 2), (12, y + 18), col, -1)

        put_text(panel, f"{cls.upper()}", (16, y + 14), scale=0.42, color=col)
        put_text(panel, f"{conf:.0%}", (INFO_W - 90, y + 14), scale=0.38,
                 color=C["dim"], shadow=False)
        if dist:
            put_text(panel, f"{dist:.1f}m", (INFO_W - 45, y + 14), scale=0.45,
                     color=zone_col, thickness=1)
            draw_distance_bar(panel, 16, y + 20, dist,
                              width=INFO_W - 60, height=3)
        y += 34

    # Alert banner at bottom
    closest = sorted_dets[0] if sorted_dets else None
    if closest:
        d = closest.get("dist")
        if d and d < ZONE_CRITICAL:
            pulse      = int(abs(math.sin(time.time() * 5)) * 200) + 55
            banner_col = (0, 0, pulse)
            cv2.rectangle(panel, (0, INFO_H - 36), (INFO_W, INFO_H), banner_col, -1)
            put_text(panel,
                     f"!! CRITICAL: {closest['class'].upper()} {d:.1f}m !!",
                     (8, INFO_H - 14), scale=0.46, color=C["white"], thickness=1)
        elif d and d < ZONE_WARNING:
            cv2.rectangle(panel, (0, INFO_H - 36), (INFO_W, INFO_H),
                          (0, 60, 100), -1)
            put_text(panel, f"WARNING: {closest['class'].upper()} {d:.1f}m",
                     (8, INFO_H - 14), scale=0.44, color=C["neon_yellow"])

    cv2.rectangle(panel, (0, 0), (INFO_W - 1, INFO_H - 1), C["neon_cyan"], 1)
    return panel


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN FRAME COMPOSITOR
# ══════════════════════════════════════════════════════════════════════════════

CANVAS_W = IMG_W + BEV_W    # 1280 + 320 = 1600
CANVAS_H = IMG_H            # 720

def build_canvas(frame, bev, info_panel, yolo_dets):
    """Stitch camera feed + side panels into final output canvas."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (5, 8, 12), dtype=np.uint8)

    if frame.shape[1] != IMG_W or frame.shape[0] != IMG_H:
        frame = cv2.resize(frame, (IMG_W, IMG_H))
    canvas[:IMG_H, :IMG_W] = frame

    bev_resized = cv2.resize(bev, (BEV_W, BEV_H))
    canvas[:BEV_H, IMG_W:IMG_W + BEV_W] = bev_resized

    info_y1 = BEV_H
    info_y2 = info_y1 + INFO_H
    if info_y2 <= CANVAS_H:
        canvas[info_y1:info_y2, IMG_W:IMG_W + INFO_W] = info_panel

    # Top HUD bar
    cv2.rectangle(canvas, (0, 0), (IMG_W, 28), (8, 12, 20), -1)
    put_text(canvas,
             "LIDAR + CAMERA FUSION  |  REAL-TIME OBJECT DETECTION",
             (10, 19), scale=0.50, color=C["neon_cyan"], thickness=1)
    ts = time.strftime("%H:%M:%S")
    put_text(canvas, ts, (IMG_W - 80, 19), scale=0.48, color=C["dim"])

    # Bottom status bar
    cv2.rectangle(canvas, (0, IMG_H - 22), (IMG_W, IMG_H), (8, 12, 20), -1)
    zones = []
    for det in yolo_dets:
        d = det.get("dist")
        if d and d < ZONE_CRITICAL:
            zones.append(f"CRITICAL:{det['class']}")
        elif d and d < ZONE_WARNING:
            zones.append(f"WARN:{det['class']}")
    status_txt = "  |  ".join(zones) if zones else "ALL CLEAR"
    status_col = C["neon_red"]    if any("CRITICAL" in z for z in zones) else \
                 C["neon_orange"] if zones else C["neon_green"]
    put_text(canvas, status_txt, (10, IMG_H - 6), scale=0.42, color=status_col)

    return canvas


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="LiDAR + Camera Fusion")
    parser.add_argument("--lidar",  default="lidar_with_pose.csv")
    parser.add_argument("--cam",    type=int, default=0)
    parser.add_argument("--model",  default=YOLO_MODEL)
    parser.add_argument("--record", default="")
    parser.add_argument("--conf",   type=float, default=YOLO_CONF)
    args = parser.parse_args()

    # ── Load YOLO ──────────────────────────────────────────────
    if not YOLO_OK:
        print("[FATAL] Install ultralytics:  pip install ultralytics")
        sys.exit(1)
    print(f"[INFO] Loading YOLO: {args.model}")
    model = YOLO(args.model)
    print(f"[INFO] YOLO ready — {len(model.names)} classes")

    # ── Load LiDAR CSV (optional) ──────────────────────────────
    lidar_df   = None
    scan_ids   = []
    lidar_mode = False
    if LIDAR_OK and os.path.exists(args.lidar):
        lidar_df   = pd.read_csv(args.lidar)
        scan_ids   = sorted(lidar_df["scan_id"].unique())
        lidar_mode = True
        print(f"[INFO] LiDAR CSV loaded: {len(lidar_df):,} pts | {len(scan_ids)} scans")
    else:
        print("[INFO] No LiDAR CSV found — using simulated LiDAR from YOLO detections")
        print(f"       (To use real LiDAR: --lidar your_file.csv)")

    # ── Open webcam ────────────────────────────────────────────
    print(f"[INFO] Opening camera: {args.cam}")
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.cam}")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  IMG_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMG_H)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # ── Optional video recorder ────────────────────────────────
    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.record, fourcc, 25, (CANVAS_W, CANVAS_H))
        print(f"[INFO] Recording to: {args.record}")

    # ── FPS tracker ────────────────────────────────────────────
    fps_buffer  = collections.deque(maxlen=30)
    t_prev      = time.time()
    frame_count = 0

    print("\n[LIVE] Press  Q  to quit   |   S  to screenshot\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Camera read failed — retrying...")
            time.sleep(0.05)
            continue

        frame = cv2.resize(frame, (IMG_W, IMG_H))
        frame_count += 1

        # ── FPS ──────────────────────────────────────────────
        t_now = time.time()
        fps_buffer.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        fps    = float(np.mean(fps_buffer))

        # ── YOLO inference ───────────────────────────────────
        results   = model(frame, conf=args.conf, verbose=False)[0]
        yolo_dets = []
        for box in results.boxes:
            cls_id        = int(box.cls[0])
            label         = model.names[cls_id]
            conf          = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_h         = y2 - y1
            dist          = estimate_distance(box_h, label)
            yolo_dets.append({
                "class": label,
                "conf" : round(conf, 2),
                "x1"   : x1, "y1": y1, "x2": x2, "y2": y2,
                "dist" : dist,
            })

        # ── LiDAR ────────────────────────────────────────────
        if lidar_mode and scan_ids:
            sid     = scan_ids[frame_count % len(scan_ids)]
            scan_df = lidar_df[lidar_df["scan_id"] == sid]
            scan_df = lidar_preprocess(scan_df)
            scan_df = lidar_cluster(scan_df)
            boxes   = lidar_get_boxes(scan_df)
            frame   = draw_lidar_on_frame(frame, boxes)

            # Fuse distances: prefer LiDAR over monocular estimate
            for det in yolo_dets:
                best = None
                for b in boxes:
                    u, v = lidar_to_pixel(b["cx"], b["cy"])
                    if u is None:
                        continue
                    if (det["x1"] <= u <= det["x2"] and
                            det["y1"] <= v <= det["y2"]):
                        if best is None or b["dist"] < best:
                            best = b["dist"]
                if best is not None:
                    det["dist"]     = best
                    det["dist_src"] = "LiDAR"
                else:
                    det["dist_src"] = "Mono"
        else:
            boxes = simulate_lidar_from_yolo(yolo_dets, frame.shape)

        # ── Draw YOLO detections on frame ────────────────────
        for det in yolo_dets:
            draw_detection_box(frame, det)

        # ── Scanline overlay ─────────────────────────────────
        frame = draw_scanline_overlay(frame)

        # ── Side panels ─────────────────────────────────────
        bev        = draw_bev_panel(boxes, yolo_dets, fps)
        info_panel = draw_info_panel(yolo_dets, fps, frame_count, lidar_mode)

        # ── Compose canvas ───────────────────────────────────
        canvas = build_canvas(frame, bev, info_panel, yolo_dets)

        # ── Display ──────────────────────────────────────────
        cv2.imshow("LiDAR + Camera Fusion  [Q=quit | S=screenshot]", canvas)

        if writer:
            writer.write(canvas)

        # ── Key handling ─────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fname = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(fname, canvas)
            print(f"[SNAP] Saved: {fname}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Stopped.")


# BUG FIX: was  _name_ == "_main_"  (missing double underscores — program
# would never execute the main() function)
if __name__ == "__main__":
    main()