import torch
import numpy as np

class ObjectDetector:
    def __init__(self, model_name='yolov8n.pt', confidence_threshold=0.4):
        """
        Initialize YOLOv8n object detector.
        Auto-downloads model weights on first run (~6MB).
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is not installed. Run: pip install ultralytics"
            )
        
        self.confidence_threshold = confidence_threshold
        
        # Determine device
        if torch.cuda.is_available():
            self.device = 'cuda'
        else:
            self.device = 'cpu'
        
        print(f"Loading YOLOv8n model on {self.device.upper()}...")
        self.model = YOLO(model_name)
        self.model.to(self.device)
        print("YOLOv8n model loaded successfully.")
    
    def detect(self, frame):
        """
        Run object detection on a frame.
        
        Args:
            frame: BGR numpy array (OpenCV format)
            
        Returns:
            List of detections, each dict with:
                - name: str (class name)
                - bbox: [x1, y1, x2, y2] (pixel coordinates)
                - confidence: float
        """
        results = self.model(frame, verbose=False, conf=self.confidence_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
                
            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy().tolist()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                name = result.names[cls_id]
                
                detections.append({
                    'name': name,
                    'bbox': [int(b) for b in bbox],
                    'confidence': float(round(conf, 2))
                })
        
        return detections
    
    # Known real-world heights for pinhole distance calculation (meters)
    KNOWN_HEIGHTS = {
        'person': 1.7, 'bicycle': 1.1, 'car': 1.5, 'motorcycle': 1.2,
        'bus': 3.0, 'truck': 3.5, 'traffic light': 0.6, 'stop sign': 0.75,
        'fire hydrant': 0.5, 'dog': 0.5, 'cat': 0.3, 'horse': 1.6, 'cow': 1.4,
    }

    def get_object_distances(self, detections, depth_map, scale_factor=10.0,
                             focal_length=500.0):
        """
        Estimate distance for each detected object using:
          1. Pinhole model (for known objects): d = focal_length × real_height / pixel_height
          2. Depth model fallback: depth-map based distance with dynamic scale
        
        Args:
            detections: list of detection dicts from detect()
            depth_map: raw depth map from Depth Anything V2
            scale_factor: dynamic calibration factor (from ObjectTracker)
            focal_length: camera focal length in pixels (from ObjectTracker)
            
        Returns:
            Updated detections with 'distance', 'raw_depth', 'pinhole_distance'
        """
        if depth_map is None or len(detections) == 0:
            return detections
        
        h, w = depth_map.shape[:2]
        
        # Normalize depth map to 0-1
        depth_min = depth_map.min()
        depth_max = depth_map.max()
        
        if depth_max - depth_min > 1e-6:
            norm_depth = (depth_map - depth_min) / (depth_max - depth_min)
        else:
            norm_depth = np.zeros_like(depth_map)
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            
            # ── Pinhole distance for known objects ──────────────────
            pixel_height = y2 - y1
            name = det['name']
            if name in self.KNOWN_HEIGHTS and pixel_height > 10:
                real_h = self.KNOWN_HEIGHTS[name]
                pinhole_d = (focal_length * real_h) / pixel_height
                det['pinhole_distance'] = float(round(max(0.3, min(60.0, pinhole_d)), 1))
            else:
                det['pinhole_distance'] = None
            
            # ── Depth-model distance (fallback) ─────────────────────
            # Clamp to depth map dimensions
            x1c = max(0, min(x1, w - 1))
            y1c = max(0, min(y1, h - 1))
            x2c = max(0, min(x2, w - 1))
            y2c = max(0, min(y2, h - 1))
            
            if x2c <= x1c or y2c <= y1c:
                det['distance'] = det['pinhole_distance'] or -1.0
                det['raw_depth'] = 0.0
                continue
            
            # Midpoint of bounding box — sample a 4px radius circle
            cx = (x1c + x2c) // 2
            cy = (y1c + y2c) // 2
            r = 4  # radius in pixels
            
            # Extract small patch around midpoint
            py1 = max(0, cy - r)
            py2 = min(h, cy + r + 1)
            px1 = max(0, cx - r)
            px2 = min(w, cx + r + 1)
            
            patch = norm_depth[py1:py2, px1:px2]
            
            if patch.size == 0:
                det['distance'] = det['pinhole_distance'] or -1.0
                det['raw_depth'] = 0.0
                continue
            
            # Create circular mask within the patch
            patch_h, patch_w = patch.shape
            yy, xx = np.ogrid[:patch_h, :patch_w]
            center_y = cy - py1
            center_x = cx - px1
            mask = ((yy - center_y) ** 2 + (xx - center_x) ** 2) <= r * r
            
            masked_vals = patch[mask]
            if masked_vals.size == 0:
                det['distance'] = det['pinhole_distance'] or -1.0
                det['raw_depth'] = 0.0
                continue
            
            # Higher depth value = closer in Depth Anything V2
            avg_depth = float(np.mean(masked_vals))
            det['raw_depth'] = float(round(avg_depth, 4))
            
            # Convert to approximate distance using dynamic scale
            if avg_depth > 0.01:
                distance_meters = round(scale_factor * (1.0 - avg_depth) + 0.5, 1)
                distance_meters = max(0.3, distance_meters)
            else:
                distance_meters = float(round(scale_factor + 0.5, 1))
            
            det['distance'] = float(distance_meters)
        
        return detections

