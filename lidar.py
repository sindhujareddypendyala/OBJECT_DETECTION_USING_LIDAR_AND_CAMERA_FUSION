import os
import math
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
import cv2

# Import configurations and drawing utilities
from utils import (
    MIN_RANGE, MAX_RANGE, DBSCAN_EPS, DBSCAN_MIN,
    FX, FY, CX, CY, OBJ_HEIGHTS, C, LIDAR_COLORS,
    distance_color, alpha_blend, IMG_W, IMG_H
)

def lidar_preprocess(scan_df):
    """Filters points to be within the min and max distance range."""
    # Check if distance is already present, else compute it
    if "point_distance_m" not in scan_df.columns:
        xs = scan_df["point_x_local"].values
        ys = scan_df["point_y_local"].values
        zs = scan_df["point_z_local"].values if "point_z_local" in scan_df.columns else np.zeros(len(scan_df))
        scan_df = scan_df.copy()
        scan_df["point_distance_m"] = np.sqrt(xs**2 + ys**2 + zs**2)

    mask = ((scan_df["point_distance_m"] >= MIN_RANGE) &
            (scan_df["point_distance_m"] <= MAX_RANGE))
    return scan_df[mask].copy()

def lidar_cluster(scan_df):
    """Performs DBSCAN clustering on the 2D local coordinates (X, Y)."""
    if scan_df.empty:
        scan_df = scan_df.copy()
        scan_df["cluster_id"] = -1
        return scan_df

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
    """Computes bounding boxes, point counts, and distances for DBSCAN clusters."""
    boxes = []
    if scan_df.empty or "cluster_id" not in scan_df.columns:
        return boxes

    for cid, grp in scan_df.groupby("cluster_id"):
        if cid == -1:
            continue
        xs = grp["point_x_local"].values
        ys = grp["point_y_local"].values
        xmn, xmx = xs.min(), xs.max()
        ymn, ymx = ys.min(), ys.max()
        
        cx_ = (xmn + xmx) / 2
        cy_ = (ymn + ymx) / 2
        
        # Calculate Euclidean distance from origin (x=0, y=0)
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
    """Classifies a LiDAR cluster bounding box based on its dimension size."""
    size = max(box["width"], box["height"])
    if size < 0.3:   return "Small Object"
    elif size < 0.8: return "Person / Pillar"
    elif size < 2.0: return "Vehicle"
    else:            return "Wall / Large Structure"

def lidar_to_pixel(lx, ly, lz=0.0):
    """Projects LiDAR 3D coordinates (x=forward, y=left, z=up) into Camera pixels."""
    # Camera frame conversion: xc=right (ly), yc=down (-lz), zc=forward (lx)
    xc, yc, zc = ly, -lz, lx   
    if zc <= 0.1:
        return None, None
    u = int(FX * xc / zc + CX)
    v = int(FY * yc / zc + CY)
    if 0 <= u < IMG_W and 0 <= v < IMG_H:
        return u, v
    return None, None

def draw_point_cloud_on_frame(frame, scan_df):
    """Projects and renders raw LiDAR points onto the camera frame."""
    if scan_df is None or scan_df.empty:
        return frame

    if not all(col in scan_df.columns for col in ["point_x_local", "point_y_local"]):
        return frame

    overlay = frame.copy()
    lxs = scan_df["point_x_local"].values
    lys = scan_df["point_y_local"].values
    lzs = scan_df["point_z_local"].values if "point_z_local" in scan_df.columns else np.zeros(len(scan_df))
    dists = scan_df["point_distance_m"].values if "point_distance_m" in scan_df.columns else np.sqrt(lxs**2 + lys**2 + lzs**2)

    for lx, ly, lz, d in zip(lxs, lys, lzs, dists):
        u, v = lidar_to_pixel(lx, ly, lz)
        if u is not None and v is not None:
            # Color based on point distance
            col = distance_color(d)
            cv2.circle(overlay, (u, v), 2, col, -1)

    return alpha_blend(frame, overlay, 0.4)

def simulate_lidar_from_yolo(yolo_dets, frame_shape):
    """Generates synthetic LiDAR clusters around camera detections if physical CSV is missing."""
    h, w = frame_shape[:2]
    boxes = []
    for i, det in enumerate(yolo_dets):
        dist = det.get("dist", 3.0) or 3.0
        # Map center X coordinate to lateral offset
        img_cx  = (det["x1"] + det["x2"]) / 2
        img_frac = (img_cx / w) - 0.5
        lateral  = img_frac * dist * 0.8
        
        size     = OBJ_HEIGHTS.get(det["class"], OBJ_HEIGHTS["default"]) * 0.6
        half_w   = size / 2
        half_h   = size * 0.6 / 2
        
        boxes.append({
            "id"    : i,
            "cx"    : dist,
            "cy"  : lateral,
            "width" : size,
            "height": size * 0.6,
            "n_pts" : 12,
            "x_min" : dist - half_w,
            "y_min" : lateral - half_h,
            "dist"  : round(dist, 2),
            "cls"   : det["class"],
        })
    return boxes