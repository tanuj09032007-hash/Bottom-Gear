import cv2
import numpy as np

class UIDisplay:
    def __init__(self, window_name="Depth Analysis"):
        self.window_name = window_name
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.font_color = (255, 255, 255)
        self.font_thickness = 1
        
        self.last_ollama_text = ""
        self.last_update_time = 0

    def update(self, frame, depth_map_vis, stats, ollama_text, fps):
        """
        Update the display with new frame and depth map.
        """
        # Resize depth map to match frame size if needed
        if frame.shape[:2] != depth_map_vis.shape[:2]:
            depth_map_vis = cv2.resize(depth_map_vis, (frame.shape[1], frame.shape[0]))
            
        # Combine frame and depth map side by side
        combined = np.hstack((frame, depth_map_vis))
        
        # Add overlay text
        self._draw_overlay(combined, stats, fps)
        
        # Add Ollama panel
        combined_with_panel = self._add_ollama_panel(combined, ollama_text)
        
        cv2.imshow(self.window_name, combined_with_panel)
        
        return cv2.waitKey(1) & 0xFF

    def _draw_overlay(self, image, stats, fps):
        """
        Draw stats and FPS on the image.
        """
        y_offset = 30
        line_height = 25
        
        # FPS
        cv2.putText(image, f"FPS: {fps:.1f}", (10, y_offset), self.font, self.font_scale, (0, 255, 0), 2)
        y_offset += line_height
        
        # Depth Stats
        cv2.putText(image, f"Avg Depth: {stats['average_depth']:.2f}m", (10, y_offset), self.font, self.font_scale, self.font_color, self.font_thickness)
        y_offset += line_height
        cv2.putText(image, f"Closest: {stats['closest_object']:.2f}m", (10, y_offset), self.font, self.font_scale, self.font_color, self.font_thickness)
        y_offset += line_height
        cv2.putText(image, f"Farthest: {stats['farthest_object']:.2f}m", (10, y_offset), self.font, self.font_scale, self.font_color, self.font_thickness)

    def _add_ollama_panel(self, image, text):
        """
        Add a panel on the right side for Ollama output.
        """
        panel_width = 300
        height, width, _ = image.shape
        
        panel = np.zeros((height, panel_width, 3), dtype=np.uint8)
        
        # Draw text on panel
        y_offset = 30
        cv2.putText(panel, "AI Analysis (Ollama):", (10, y_offset), self.font, self.font_scale, (0, 255, 255), 2)
        y_offset += 30
        
        # Wrap text
        wrapped_text = self._wrap_text(text, panel_width - 20)
        for line in wrapped_text:
            cv2.putText(panel, line, (10, y_offset), self.font, 0.5, (200, 200, 200), 1)
            y_offset += 20
            
        return np.hstack((image, panel))

    def _wrap_text(self, text, max_width_pixels):
        """
        Simple text wrapping.
        """
        words = text.split(' ')
        lines = []
        current_line = []
        
        for word in words:
            current_line.append(word)
            # Check width
            line_str = ' '.join(current_line)
            (w, h), _ = cv2.getTextSize(line_str, self.font, 0.5, 1)
            
            if w > max_width_pixels:
                current_line.pop()
                lines.append(' '.join(current_line))
                current_line = [word]
                
        if current_line:
            lines.append(' '.join(current_line))
            
        return lines

    def close(self):
        cv2.destroyAllWindows()
