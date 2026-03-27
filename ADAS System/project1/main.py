import cv2
import time
import sys
import threading
import torch
from video_input import VideoInput
from depth_model import DepthModel
from ollama_client import OllamaClient
from ui_display import UIDisplay
from utils import calculate_fps, normalize_depth_map, get_depth_stats, build_prompt

# Limit CPU thread usage for efficiency (only relevant if using CPU)
if not torch.cuda.is_available():
    torch.set_num_threads(4)
else:
    # Optimize for GPU
    torch.backends.cudnn.benchmark = True

def main():
    print("Initializing Live Video Depth Analysis System...")
    
    # 1. User Input
    video_path = input("Enter video path or press ENTER to use webcam: ").strip()
    
    # 2. Initialize Components
    try:
        video_input = VideoInput(video_path)
    except Exception as e:
        print(f"Error initializing video input: {e}")
        return

    print("Loading Depth Anything V2 model... (this may take a moment)")
    try:
        # Assuming 'vits' model for speed, user can change in code if needed
        depth_model = DepthModel(model_type='vits', checkpoint_path='checkpoints/depth_anything_v2_vits.pth')
        print(f"Model loaded successfully on device: {depth_model.device.upper()}")
    except Exception as e:
        print(f"Error loading depth model: {e}")
        return

    ollama_client = OllamaClient()
    ui_display = UIDisplay()
    
    print("System ready. Press 'q' to quit.")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = video_input.read_frame()
            if not ret:
                print("End of video stream.")
                break
            
            # Print resolution once for debugging
            if frame_count == 0:
                 print("Video resolution:", frame.shape[1], "x", frame.shape[0])

            # Resize frame BEFORE depth inference for performance
            frame = cv2.resize(frame, (512, 288))

            frame_count += 1
            
            # Frame skipping logic (process every 2nd frame)
            if frame_count % 2 != 0:
                continue
            
            # Run Depth Estimation with no_grad
            with torch.no_grad():
                depth_map = depth_model.predict(frame)
            
            # Normalize for visualization
            depth_vis = normalize_depth_map(depth_map)
            
            # Calculate Stats
            stats = get_depth_stats(depth_map)
            
            # Ollama Analysis (every 10 seconds)
            prompt = build_prompt(stats)
            ollama_response = ollama_client.get_analysis(prompt)
            
            # Calculate FPS
            fps = calculate_fps(start_time, frame_count)
            
            # Update Display
            key = ui_display.update(frame, depth_vis, stats, ollama_response, fps)
            
            if key == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        print("Shutting down...")
        video_input.release()
        ui_display.close()

if __name__ == "__main__":
    main()





