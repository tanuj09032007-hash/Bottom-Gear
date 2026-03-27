import os
import requests
import sys
import subprocess
import shutil

# Model URLs from official Depth Anything V2 Hugging Face
MODEL_URLS = {
    'vits': 'https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth',
    'vitb': 'https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth',
    'vitl': 'https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth'
}

def clone_repo():
    """
    Clone the Depth-Anything-V2 repository if it doesn't exist.
    """
    repo_dir = "Depth-Anything-V2"
    
    if os.path.exists(repo_dir):
        print(f"'{repo_dir}' folder already exists. Skipping clone.")
        return True

    print(f"Cloning Depth-Anything-V2 repository into '{repo_dir}'...")
    try:
        # Check if git is installed
        subprocess.run(["git", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        
        # Clone the repo
        subprocess.run(["git", "clone", "https://github.com/DepthAnything/Depth-Anything-V2"], check=True)
        print("Successfully cloned repository.")
        return True
    except FileNotFoundError:
        print("\nError: 'git' command not found.")
        print("Please install Git from https://git-scm.com/downloads")
        print("OR manually download the repository ZIP from:")
        print("https://github.com/DepthAnything/Depth-Anything-V2/archive/refs/heads/main.zip")
        print(f"Extract it and rename the folder to '{repo_dir}'.")
        return False
    except subprocess.CalledProcessError as e:
        print(f"\nError cloning repository: {e}")
        return False
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        return False

def download_file(url, filename):
    print(f"Downloading {filename}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024 * 1024 # 1MB
        
        with open(filename, 'wb') as f:
            downloaded = 0
            for data in response.iter_content(block_size):
                f.write(data)
                downloaded += len(data)
                if total_size > 0:
                    percent = downloaded * 100 / total_size
                    print(f"\rProgress: {percent:.1f}%", end='')
        print("\nDownload complete.")
        return True
    except Exception as e:
        print(f"\nError downloading {filename}: {e}")
        return False

def setup_models():
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
        
    print("\nSelect Depth Anything V2 Model to download:")
    print("1. Small (vits) - Fastest, recommended for CPU/Real-time (Default)")
    print("2. Base (vitb) - Balanced")
    print("3. Large (vitl) - Most accurate, slower")
    
    choice = input("Enter choice (1/2/3) [1]: ").strip()
    
    if choice == '2':
        model_key = 'vitb'
    elif choice == '3':
        model_key = 'vitl'
    else:
        model_key = 'vits'
        
    url = MODEL_URLS[model_key]
    filename = f"checkpoints/depth_anything_v2_{model_key}.pth"
    
    if os.path.exists(filename):
        print(f"Model file '{filename}' already exists.")
        overwrite = input("Overwrite? (y/N): ").strip().lower()
        if overwrite != 'y':
            return

    download_file(url, filename)

def main():
    print("=== Live Video Depth Analysis Setup ===\n")
    
    # Step 1: Clone Repository
    if not clone_repo():
        print("\nSetup incomplete due to repository cloning error.")
        return

    # Step 2: Download Models
    setup_models()
    
    print("\n=== Setup Complete! ===")
    print("You can now run the application with:")
    print("python main.py")

if __name__ == "__main__":
    main()

