import numpy as np
from lidar import lidar_to_pixel

def match_clusters_to_detections(yolo_dets, lidar_clusters, scan_df=None):
    """
    Fuses YOLO detections with LiDAR clusters.
    
    1. Points Voting (if scan_df is available): Calculates how many points of each 
       LiDAR cluster fall inside each YOLO bounding box. The cluster with the most 
       votes inside a detection box is matched to it.
    2. Centroid Projection (Fallback): Maps the cluster's center of mass into 
       pixel coordinates. If it falls inside a YOLO bounding box, it is matched.
       
    Replaces the YOLO object's monocular distance with the matched LiDAR distance.
    Sets 'dist_src' to 'LiDAR' if fused, otherwise keeps 'Mono'.
    """
    if not lidar_clusters:
        for det in yolo_dets:
            det["dist_src"] = "Mono"
        return yolo_dets

    # 1. Try Points-in-Box Voting if raw scan data is provided
    if scan_df is not None and not scan_df.empty and "cluster_id" in scan_df.columns:
        # Precompute projected pixel coordinates for all points in clusters
        cluster_points_proj = []
        lxs = scan_df["point_x_local"].values
        lys = scan_df["point_y_local"].values
        lzs = scan_df["point_z_local"].values if "point_z_local" in scan_df.columns else np.zeros(len(scan_df))
        cids = scan_df["cluster_id"].values
        
        for lx, ly, lz, cid in zip(lxs, lys, lzs, cids):
            if cid == -1:
                continue
            u, v = lidar_to_pixel(lx, ly, lz)
            if u is not None and v is not None:
                cluster_points_proj.append((u, v, int(cid)))
                
        # Match each YOLO detection box by counting matching projected points
        for det in yolo_dets:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            votes = {}
            for u, v, cid in cluster_points_proj:
                if x1 <= u <= x2 and y1 <= v <= y2:
                    votes[cid] = votes.get(cid, 0) + 1
            
            # Find cluster with highest votes
            if votes:
                best_cid = max(votes, key=votes.get)
                # Find cluster metadata
                matched_cluster = next((c for c in lidar_clusters if c["id"] == best_cid), None)
                if matched_cluster:
                    det["dist"] = matched_cluster["dist"]
                    det["dist_src"] = "LiDAR"
                    det["lidar_match_id"] = best_cid
                    continue
            
            # If no point votes inside the box, fall back to centroid projection for this detection
            match_via_centroid(det, lidar_clusters)
            
    else:
        # 2. Centroid Projection Method only (Simulated LiDAR or no raw scan_df)
        for det in yolo_dets:
            match_via_centroid(det, lidar_clusters)

    return yolo_dets

def match_via_centroid(det, lidar_clusters):
    """Fallback method: Matches a YOLO box to the closest LiDAR cluster whose centroid projects inside it."""
    x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
    best_cluster = None
    min_dist = float('inf')
    
    for c in lidar_clusters:
        u, v = lidar_to_pixel(c["cx"], c["cy"])
        if u is not None and v is not None:
            if x1 <= u <= x2 and y1 <= v <= y2:
                # Select the closest matching cluster
                if c["dist"] < min_dist:
                    min_dist = c["dist"]
                    best_cluster = c
                    
    if best_cluster is not None:
        det["dist"] = best_cluster["dist"]
        det["dist_src"] = "LiDAR"
        det["lidar_match_id"] = best_cluster["id"]
    else:
        det["dist_src"] = "Mono"
