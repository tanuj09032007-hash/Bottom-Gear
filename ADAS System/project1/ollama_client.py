import requests
import time
import threading
import json

class OllamaClient:
    def __init__(self, model_name="qwen3:4b", endpoint="http://localhost:11434/api/generate"):
        self.model_name = model_name
        self.endpoint = endpoint
        self.last_response = ""
        self.last_request_time = 0
        self.is_processing = False
        self.response_lock = threading.Lock()
        self.warmup()

    def warmup(self):
        payload = {
            "model": self.model_name,
            "prompt": "System ready.",
            "stream": False,
            "options": {
                "temperature": 0
            }
        }

        try:
            requests.post(self.endpoint, json=payload, timeout=10)
        except:
            pass

    def get_analysis(self, prompt):
        """
        Request analysis from Ollama.
        This method is non-blocking and will return immediately if a request is already in progress.
        """
        current_time = time.time()
        
        # Check if 10 seconds have passed since last request
        if current_time - self.last_request_time < 10:
            return self.last_response
            
        # Check if a request is already in progress
        with self.response_lock:
            if self.is_processing:
                return self.last_response
            self.is_processing = True
            
        # Start a new thread for the request
        self.last_request_time = current_time
        threading.Thread(
            target=self._send_request, 
            args=(prompt,),
            daemon=True
        ).start()
        
        return self.last_response

    def _send_request(self, prompt):
        """
        Internal method to send request to Ollama.
        """
        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "num_predict": 60
                }
            }
            
            response = requests.post(self.endpoint, json=payload, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            response_text = data.get("response", "").strip()
            
            # Limit to 2 lines
            lines = response_text.split('\n')
            if len(lines) > 2:
                response_text = '\n'.join(lines[:2])
            
            with self.response_lock:
                self.last_response = response_text
                
        except requests.exceptions.Timeout:
            print("Ollama request timed out.")
            with self.response_lock:
                self.last_response = "Error: Request timed out."
        except requests.exceptions.ConnectionError:
            print("Ollama connection error.")
            with self.response_lock:
                self.last_response = "Error: Connection failed."
        except Exception as e:
            print(f"Error communicating with Ollama: {e}")
            with self.response_lock:
                self.last_response = f"Error: {str(e)}"
        finally:
            with self.response_lock:
                self.is_processing = False

    def get_last_response(self):
        with self.response_lock:
            return self.last_response



