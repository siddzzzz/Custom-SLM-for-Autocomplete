import uvicorn
import sys
import os

# Ensure the project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    print(f"Running UI with Python: {sys.executable}")
    try:
        import torch
        print(f"Torch version: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("WARNING: CUDA not available for UI.")
    except ImportError:
        print("ERROR: Torch not found in this environment. Make sure you activated the correct environment.")
        sys.exit(1)

    # Run the uvicorn server programmatically
    # This ensures we use the same environment as this script
    uvicorn.run("src.ui.app:app", host="127.0.0.1", port=8000, reload=True)
