import cv2
import os

class VideoInput:
    def __init__(self, source=None):
        """
        Initialize video capture.
        If source is None or empty string, use webcam (0).
        Otherwise, use the provided file path.
        """
        self.source = source
        self.cap = None
        self.width = 0
        self.height = 0
        self.fps = 0
        
        self._setup_capture()

    def _setup_capture(self):
        if not self.source:
            print("Using webcam...")
            self.cap = cv2.VideoCapture(0)
        else:
            if not os.path.exists(self.source):
                raise FileNotFoundError(f"Video file not found: {self.source}")
            print(f"Using video file: {self.source}")
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise RuntimeError("Could not open video source.")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

    def read_frame(self):
        """
        Read a frame from the video source.
        Returns (ret, frame).
        """
        if self.cap is None:
            return False, None
        
        ret, frame = self.cap.read()
        
        # If video file ends, loop it? Or just stop?
        # For this requirement, let's just return False to stop or handle in main loop.
        # But for continuous analysis, looping might be better for files.
        # Let's stick to standard behavior: return False at end.
        
        return ret, frame

    def release(self):
        if self.cap:
            self.cap.release()
