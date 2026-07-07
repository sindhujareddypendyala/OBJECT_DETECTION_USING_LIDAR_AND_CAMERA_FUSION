import cv2
import numpy as np
import math
import time

# Import configuration and drawings
from utils import (
    C, CLASS_COLORS, LIDAR_COLORS, ZONE_CRITICAL, ZONE_WARNING, ZONE_CAUTION,
    MAX_RANGE, IMG_W, IMG_H, put_text, distance_color, draw_rounded_rect
)
from lidar import classify_lidar, lidar_to_pixel

BEV_W, BEV_H = 320, 320
INFO_W, INFO_H = 320, 360
CANVAS_W = IMG_W + BEV_W    # 1280 + 320 = 1600
CANVAS_H = IMG_H            # 720

def draw_scanline_overlay(frame):
    """Applies a subtle scanline CRT effect for a high-tech/futuristic aesthetic."""
    overlay = np.zeros_like(frame)
    for y in range(0, IMG_H, 4):
        overlay[y, :] = (0, 0, 0)
    return cv2.addWeighted(frame, 0.92, overlay, 0.08, 0)

def draw_corner_brackets(img, x1, y1, x2, y2, color, length=18, thickness=2):
    """Draws HUD style brackets around bounding boxes instead of full outlines."""
    pts = [
        # Top-left corner
        ((x1, y1 + length), (x1, y1), (x1 + length, y1)),
        # Top-right corner
        ((x2 - length, y1), (x2, y1), (x2, y1 + length)),
        # Bottom-left corner
        ((x1, y2 - length), (x1, y2), (x1 + length, y2)),
        # Bottom-right corner
        ((x2 - length, y2), (x2, y2), (x2, y2 - length)),
    ]
    for p in pts:
        cv2.polylines(img, [np.array(p)], False, color, thickness, cv2.LINE_AA)

def draw_distance_bar(img, x, y, dist_m, max_dist=10.0, width=80, height=6):
    """Draws a horizontal progress bar indicating object distance relative to safety zones."""
    ratio  = min(dist_m / max_dist, 1.0)
    col    = distance_color(dist_m)
    cv2.rectangle(img, (x, y), (x + width, y + height), C["grid"], 1)
    fill_w = int(ratio * width)
    if fill_w > 0:
        cv2.rectangle(img, (x, y), (x + fill_w, y + height), col, -1)

def get_alert_color_and_status(dist):
    """Returns the safety zone color and alert level string based on distance."""
    if dist is None:
        return C["neon_green"], "SAFE"
    if dist < 1.5:
        # Danger level: Red flashing box
        pulse = abs(math.sin(time.time() * 12))
        col = C["neon_red"] if pulse > 0.5 else (100, 100, 255)
        return col, "DANGER"
    elif dist < 3.0:
        # Warning level: Orange box
        return C["neon_orange"], "WARNING"
    elif dist < 5.0:
        # Caution level: Yellow box
        return C["neon_yellow"], "CAUTION"
    # Safe level: Green box
    return C["neon_green"], "SAFE"

def draw_detection_box(img, det, is_closest=False):
    """Draws a complete YOLO/Fused detection box with corner brackets, HUD labels, and range indicators."""
    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
    cls  = det["class"]
    conf = det["conf"]
    dist = det.get("dist")
    src  = det.get("dist_src", "Mono")
    track_id = det.get("track_id")
    ttc = det.get("ttc")
    speed = det.get("speed")
    
    col, status = get_alert_color_and_status(dist)
    
    # Visual thickness & pulsing for nearest dangerous object
    thickness = 2
    if is_closest:
        thickness = 3
        if status in ["DANGER", "WARNING"]:
            pulse_scale = 0.04 * math.sin(time.time() * 10)
            dw = int((x2 - x1) * pulse_scale)
            dh = int((y2 - y1) * pulse_scale)
            x1_p, y1_p = max(0, x1 - dw), max(0, y1 - dh)
            x2_p, y2_p = min(img.shape[1] - 1, x2 + dw), min(img.shape[0] - 1, y2 + dh)
            
            overlay_pulse = img.copy()
            cv2.rectangle(overlay_pulse, (x1_p, y1_p), (x2_p, y2_p), col, 2, cv2.LINE_AA)
            cv2.addWeighted(overlay_pulse, 0.4, img, 0.6, 0, img)

    # Corners brackets
    draw_corner_brackets(img, x1, y1, x2, y2, col, length=20, thickness=thickness)
    
    # Semi-transparent box outline glow
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 1)
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)

    # Compose tactical HUD label
    label_parts = []
    track_str = f"#{track_id} " if track_id is not None else ""
    warning_icon = "[!] " if is_closest and status in ["WARNING", "DANGER"] else ""
    
    label_parts.append(f"{warning_icon}{track_str}{cls.upper()}")
    if conf:
        label_parts.append(f"{conf:.0%}")
    if dist:
        label_parts.append(f"{dist:.1f}m ({src[:3]})")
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

    # TTC and Speed display pill below bounding box
    if dist is not None:
        ttc_parts = []
        if speed is not None and abs(speed) > 0.05:
            # Positive speed means closing rate (getting closer)
            closing_sign = "+" if speed > 0 else ""
            ttc_parts.append(f"v: {closing_sign}{speed:.1f}m/s")
        if ttc is not None:
            ttc_parts.append(f"TTC: {ttc:.1f}s")
            
        if ttc_parts:
            ttc_label = " | ".join(ttc_parts)
            (tw_t, th_t), _ = cv2.getTextSize(ttc_label, font, 0.38, 1)
            ly_t1 = y2 + 12
            cv2.rectangle(img, (x1, ly_t1 - 10), (x1 + tw_t + 6, ly_t1 + 4), C["panel_bg"], -1)
            cv2.rectangle(img, (x1, ly_t1 - 10), (x1 + tw_t + 6, ly_t1 + 4), col, 1)
            put_text(img, ttc_label, (x1 + 3, ly_t1 - 1), scale=0.38, color=col, thickness=1)

    # Distance indicator bar
    if dist:
        draw_distance_bar(img, x1, y2 + 2, dist, width=min(x2 - x1, 100), height=4)

    # Crosshair marker at center of detection
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.drawMarker(img, (mx, my), col, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

def draw_lidar_on_frame(frame, boxes):
    """Draws projected 3D LiDAR cluster bounding boxes onto the 2D camera frame."""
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
            
            tag = f"[LIDAR] {box['dist']}m"
            put_text(out, tag, (u1 + 2, v1 - 4), scale=0.38, color=col)
    return out

def draw_bev_panel(boxes, yolo_dets, fps):
    """Renders the Bird's Eye View (BEV) radar showing object positions top-down."""
    bev = np.full((BEV_H, BEV_W, 3), C["panel_bg"], dtype=np.uint8)

    # Scaling factor from meters to pixels
    scale = (BEV_W * 0.42) / MAX_RANGE
    ox, oy = BEV_W // 2, BEV_H - 30   # Sensor origin is at bottom-center

    # Radial radar grid rings
    for r_m in [2, 4, 6, 8]:
        r_px = int(r_m * scale)
        cv2.circle(bev, (ox, oy), r_px, C["grid"], 1, cv2.LINE_AA)
        put_text(bev, f"{r_m}m", (ox + r_px + 2, oy - 4),
                 scale=0.3, color=C["dim"], shadow=False)

    # Field of View (FOV) cone lines (~70 degrees)
    angle_half = 35
    for ang in [-angle_half, angle_half]:
        rad = math.radians(90 + ang)
        ex  = int(ox + MAX_RANGE * scale * math.cos(rad))
        ey  = int(oy - MAX_RANGE * scale * math.sin(rad))
        cv2.line(bev, (ox, oy), (ex, ey), C["grid"], 1, cv2.LINE_AA)

    # Colored safety zone arcs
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

    # Draw LiDAR clusters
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

    # Draw host vehicle icon (cybernetic cyan triangle)
    tri = np.array([(ox, oy - 14), (ox - 8, oy + 6), (ox + 8, oy + 6)], np.int32)
    cv2.fillPoly(bev, [tri], C["neon_cyan"])
    cv2.polylines(bev, [tri], True, C["white"], 1, cv2.LINE_AA)

    # Panel Title & FPS
    put_text(bev, "BEV RADAR", (8, 18), scale=0.50, color=C["neon_cyan"], thickness=1)
    put_text(bev, f"{fps:.0f} FPS", (BEV_W - 68, 18), scale=0.45, color=C["neon_green"], thickness=1)

    cv2.rectangle(bev, (0, 0), (BEV_W - 1, BEV_H - 1), C["neon_cyan"], 1)
    return bev

def draw_info_panel(dets, fps, frame_count, lidar_mode, inf_time_ms=0.0):
    """Renders the statistics table and list of detected objects sorted by distance."""
    panel = np.full((INFO_H, INFO_W, 3), C["panel_bg"], dtype=np.uint8)

    # Header
    cv2.rectangle(panel, (0, 0), (INFO_W, 30), (15, 25, 35), -1)
    put_text(panel, "SYSTEM STATUS HUD", (8, 20), scale=0.52, color=C["neon_cyan"], thickness=1)

    mode_txt = "LIDAR+CAM" if lidar_mode else "CAM ONLY"
    mode_col = C["neon_green"] if lidar_mode else C["neon_orange"]
    cv2.rectangle(panel, (INFO_W - 90, 4), (INFO_W - 4, 26), mode_col, 1)
    put_text(panel, mode_txt, (INFO_W - 86, 20), scale=0.38, color=mode_col, shadow=False)

    cv2.line(panel, (0, 32), (INFO_W, 32), C["grid"], 1)

    # Get closest object info
    sorted_dets = sorted(dets, key=lambda d: d.get("dist") or 99.0)
    closest = sorted_dets[0] if sorted_dets else None
    
    nearest_class = "NONE"
    nearest_dist = "N/A"
    alert_level = "SAFE"
    alert_col = C["neon_green"]
    
    if closest:
        d = closest.get("dist")
        nearest_class = closest["class"].upper()
        if d is not None:
            nearest_dist = f"{d:.1f}m"
            alert_col, alert_level = get_alert_color_and_status(d)

    # System Status Stats (Requirement 11)
    y = 50
    stats = [
        ("DETECTIONS", str(len(dets)),     C["neon_yellow"]),
        ("FPS",        f"{fps:.1f}",       C["neon_green"] if fps >= 20 else C["neon_orange"]),
        ("NEAREST OBJ", nearest_class,     C["neon_cyan"]),
        ("NEAREST DST", nearest_dist,      alert_col),
        ("ALERT LEVEL", alert_level,       alert_col),
        ("LATENCY",    f"{inf_time_ms:.1f}ms", C["dim"]),
    ]
    
    # Render layout stats in 2 columns
    for i, (label, val, col) in enumerate(stats):
        col_x = 8 if i % 2 == 0 else (INFO_W // 2 + 8)
        row_y = y + (i // 2) * 35
        put_text(panel, label, (col_x, row_y), scale=0.32, color=C["dim"], shadow=False)
        
        # Flashing alert level for DANGER status
        if label == "ALERT LEVEL" and val == "DANGER":
            pulse = abs(math.sin(time.time() * 12))
            text_col = C["neon_red"] if pulse > 0.5 else C["white"]
            put_text(panel, val, (col_x, row_y + 14), scale=0.45, color=text_col, thickness=2)
        else:
            put_text(panel, val, (col_x, row_y + 14), scale=0.45, color=col, thickness=1 if label != "ALERT LEVEL" else 2)
            
    y += 115
    cv2.line(panel, (0, y), (INFO_W, y), C["grid"], 1)
    y += 16

    put_text(panel, "OBJECTS RANGE LIST", (8, y), scale=0.38, color=C["dim"], shadow=False)
    y += 18

    # List of objects
    for row_idx, det in enumerate(sorted_dets[:5]):
        dist = det.get("dist")
        cls  = det["class"]
        conf = det["conf"]
        src  = det.get("dist_src", "Mono")
        col  = CLASS_COLORS.get(cls, C["white"])

        if dist:
            zone_col, _ = get_alert_color_and_status(dist)
        else:
            zone_col = C["dim"]

        # Alternating row background for clean UI look
        row_bg = (18, 28, 22) if row_idx % 2 == 0 else C["panel_bg"]
        cv2.rectangle(panel, (0, y - 2), (INFO_W, y + 28), row_bg, -1)

        # Color-coded box swatch
        cv2.rectangle(panel, (4, y + 2), (12, y + 18), col, -1)

        put_text(panel, f"{cls.upper()}", (16, y + 14), scale=0.38, color=col)
        put_text(panel, f"{conf:.0%}", (INFO_W - 130, y + 14), scale=0.35, color=C["dim"], shadow=False)
        
        if dist:
            put_text(panel, f"{dist:.1f}m ({src[:3]})", (INFO_W - 85, y + 14), scale=0.38, color=zone_col, thickness=1)
            draw_distance_bar(panel, 16, y + 21, dist, width=INFO_W - 32, height=3)
        y += 34

    # Critical alert banner at the bottom of the info panel
    if closest:
        d = closest.get("dist")
        if d is not None:
            col, status = get_alert_color_and_status(d)
            if status in ["DANGER", "WARNING"]:
                pulse = int(abs(math.sin(time.time() * 8)) * 200) + 55
                banner_col = (0, 0, pulse) if status == "DANGER" else (0, 60, 100)
                text_col = C["white"] if status == "DANGER" else C["neon_yellow"]
                cv2.rectangle(panel, (0, INFO_H - 36), (INFO_W, INFO_H), banner_col, -1)
                
                banner_txt = f"!! {status}: {closest['class'].upper()} {d:.1f}m !!"
                put_text(panel, banner_txt, (8, INFO_H - 14), scale=0.42, color=text_col, thickness=1 if status != "DANGER" else 2)

    cv2.rectangle(panel, (0, 0), (INFO_W - 1, INFO_H - 1), C["neon_cyan"], 1)
    return panel

def draw_alert_banner(img, alert_text, alert_level):
    """Draws a large, glowing alert banner at the top center of the camera frame."""
    if not alert_text:
        return
        
    h, w = img.shape[:2]
    banner_h = 42
    banner_y = 35
    
    # Select color and flashing rate based on status level
    if alert_level == "DANGER":
        pulse = abs(math.sin(time.time() * 12))
        col = C["neon_red"] if pulse > 0.5 else (100, 100, 255)
    elif alert_level == "WARNING":
        col = C["neon_orange"]
    else:
        col = C["neon_yellow"]
        
    # Draw background box
    overlay = img.copy()
    cv2.rectangle(overlay, (w // 2 - 220, banner_y), (w // 2 + 220, banner_y + banner_h), C["panel_bg"], -1)
    cv2.rectangle(overlay, (w // 2 - 220, banner_y), (w // 2 + 220, banner_y + banner_h), col, 2)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
    
    # Add warning banner text
    # Shift text slightly to center it inside the box
    (tw, th), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_DUPLEX, 0.58, 2)
    tx = w // 2 - tw // 2
    put_text(img, alert_text, (tx, banner_y + 28), scale=0.58, color=col, thickness=2)

def build_canvas(frame, bev, info_panel, yolo_dets):
    """Composes the final 1600x720 window canvas containing camera stream and HUD side panels."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (5, 8, 12), dtype=np.uint8)

    # Embed camera view
    if frame.shape[1] != IMG_W or frame.shape[0] != IMG_H:
        frame = cv2.resize(frame, (IMG_W, IMG_H))
    canvas[:IMG_H, :IMG_W] = frame

    # Embed side panels
    bev_resized = cv2.resize(bev, (BEV_W, BEV_H))
    canvas[:BEV_H, IMG_W:IMG_W + BEV_W] = bev_resized

    info_y1 = BEV_H
    info_y2 = info_y1 + INFO_H
    if info_y2 <= CANVAS_H:
        canvas[info_y1:info_y2, IMG_W:IMG_W + INFO_W] = info_panel

    # Top futuristic header bar
    cv2.rectangle(canvas, (0, 0), (IMG_W, 28), (8, 12, 20), -1)
    put_text(canvas, "LIDAR + CAMERA FUSION  |  REAL-TIME OBJECT DETECTION",
             (10, 19), scale=0.50, color=C["neon_cyan"], thickness=1)
    ts = time.strftime("%H:%M:%S")
    put_text(canvas, ts, (IMG_W - 80, 19), scale=0.48, color=C["dim"])

    # Bottom status bar warning messages
    cv2.rectangle(canvas, (0, CANVAS_H - 22), (IMG_W, CANVAS_H), (8, 12, 20), -1)
    zones = []
    for det in yolo_dets:
        d = det.get("dist")
        if d and d < ZONE_CRITICAL:
            zones.append(f"CRITICAL:{det['class']}")
        elif d and d < ZONE_WARNING:
            zones.append(f"WARN:{det['class']}")
            
    status_txt = "  |  ".join(zones) if zones else "ALL SENSORS CLEAR"
    status_col = C["neon_red"] if any("CRITICAL" in z for z in zones) else \
                 C["neon_orange"] if zones else C["neon_green"]
    put_text(canvas, status_txt, (10, CANVAS_H - 6), scale=0.42, color=status_col)

    return canvas
