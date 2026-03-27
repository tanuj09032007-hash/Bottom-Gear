import torch
import cv2
import numpy as np
import os
import sys

# Add Depth-Anything-V2 to path if it exists as a subdirectory
# This handles both git clone (Depth-Anything-V2) and zip download (Depth-Anything-V2-main)
possible_paths = [
    'Depth-Anything-V2',
    'Depth-Anything-V2-main',
    'depth-anything-v2',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Depth-Anything-V2')
]

found_path = False
for path in possible_paths:
    if os.path.exists(path):
        sys.path.append(os.path.abspath(path))
        found_path = True
        break

# Try to import DepthAnythingV2
try:
    from depth_anything_v2.dpt import DepthAnythingV2
except ImportError:
    print("Error: Could not import DepthAnythingV2.")
    if found_path:
        print(f"Found repository at '{path}', but import failed.")
        print("Check if 'depth_anything_v2' folder exists inside it.")
    else:
        print("Could not find 'Depth-Anything-V2' folder.")
        print("Please ensure you have cloned the repository into this folder:")
        print("  git clone https://github.com/DepthAnything/Depth-Anything-V2")
    sys.exit(1)

class DepthModel:
    def __init__(self, model_type='vits', checkpoint_path='checkpoints/depth_anything_v2_vits.pth'):
        """
        Initialize Depth Anything V2 model.
        """
        # Force CUDA if available, otherwise fallback to CPU
        if torch.cuda.is_available():
            self.device = 'cuda'
            print("CUDA is available. Using GPU.")
        else:
            self.device = 'cpu'
            print("CUDA not available. Using CPU.")
            
        self.model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        
        if model_type not in self.model_configs:
            raise ValueError(f"Invalid model type: {model_type}")
            
        self.model = DepthAnythingV2(**self.model_configs[model_type])
        
        # Robust checkpoint path resolution
        if not os.path.exists(checkpoint_path):
            # 1. Try absolute path relative to this script's directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            abs_path = os.path.join(script_dir, checkpoint_path)
            
            # 2. Try 'checkpoints' folder in script directory
            checkpoints_dir_path = os.path.join(script_dir, 'checkpoints', os.path.basename(checkpoint_path))
            
            # 3. Try just the filename in script directory
            filename_path = os.path.join(script_dir, os.path.basename(checkpoint_path))
            
            if os.path.exists(abs_path):
                checkpoint_path = abs_path
            elif os.path.exists(checkpoints_dir_path):
                checkpoint_path = checkpoints_dir_path
            elif os.path.exists(filename_path):
                checkpoint_path = filename_path
            else:
                print(f"Warning: Checkpoint not found at {checkpoint_path}")
                print(f"Searched in: {abs_path}, {checkpoints_dir_path}, {filename_path}")
        
        try:
            print(f"Loading checkpoint from: {checkpoint_path}")
            self.model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            sys.exit(1)
            
        self.model = self.model.to(self.device).eval()
        self.device = self.device # Expose device attribute

    def predict(self, frame):
        """
        Predict depth map from a frame.
        """
        with torch.no_grad():
            depth = self.model.infer_image(frame)
        return depth


