import cv2
import numpy as np
import time

def calculate_fps(start_time, frame_count):
    """
    Calculate FPS based on elapsed time and frame count.
    """
    elapsed_time = time.time() - start_time
    if elapsed_time > 0:
        return frame_count / elapsed_time
    return 0.0

def normalize_depth_map(depth_map):
    """
    Normalize depth map for visualization.
    """
    depth_min = depth_map.min()
    depth_max = depth_map.max()
    
    if depth_max - depth_min > 1e-6:
        depth_norm = (depth_map - depth_min) / (depth_max - depth_min)
    else:
        depth_norm = np.zeros_like(depth_map)
        
    depth_vis = (depth_norm * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
    
    return depth_vis

def get_depth_stats(depth_map):
    """
    Calculate depth statistics.
    Note: Depth Anything V2 outputs relative depth where HIGHER value = CLOSER.
    We invert this so that 0.0 = Closest, 1.0 = Farthest for human intuition.
    """
    # Normalize to 0-1 range
    depth_min = depth_map.min()
    depth_max = depth_map.max()
    
    if depth_max - depth_min > 1e-6:
        normalized_map = (depth_map - depth_min) / (depth_max - depth_min)
    else:
        normalized_map = np.zeros_like(depth_map)

    # Invert: 0 = Closest, 1 = Farthest
    distance_map = 1.0 - normalized_map
    
    avg_dist = np.mean(distance_map)
    closest_val = np.min(distance_map) # Now min is closest
    farthest_val = np.max(distance_map) # Now max is farthest
    
    # Calculate Center Depth (average of central 20% region)
    h, w = distance_map.shape
    cy, cx = h // 2, w // 2
    h_crop = int(h * 0.1) # 10% each side = 20% total
    w_crop = int(w * 0.1)
    
    center_region = distance_map[cy-h_crop:cy+h_crop, cx-w_crop:cx+w_crop]
    center_dist = np.mean(center_region) if center_region.size > 0 else avg_dist
    
    variance = np.var(distance_map)
    
    return {
        "average_depth": avg_dist,
        "closest_object": closest_val,
        "farthest_object": farthest_val,
        "center_depth": center_dist,
        "depth_variance": variance
    }

def classify_collision_risk(center_depth):
    # Inverted logic: Smaller value = Closer = Higher Risk
    # 0.0 = Very Close, 1.0 = Very Far
    if center_depth < 0.3:
        return "HIGH"
    elif center_depth < 0.6:
        return "MEDIUM"
    else:
        return "LOW"

def build_prompt(stats):
    risk = classify_collision_risk(stats["center_depth"])

    prompt = f"""You are a real-time AI vision system.

Scene metrics:

Average depth: {stats['average_depth']:.3f}
Closest object: {stats['closest_object']:.3f}
Center depth: {stats['center_depth']:.3f}
Depth variance: {stats['depth_variance']:.3f}

Collision risk: {risk}

Instructions:

Respond in MAXIMUM 2 SHORT LINES.

Be concise.
Be factual.
Focus on collision risk.
Focus on spatial layout."""
    
    return prompt


