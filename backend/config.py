"""Central settings for the application."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"

# COCO class id -> (API key, label drawn on the image, BGR colour)
CLASSES = {
    0: ("pedestrian", "Pedestrian", (94, 197, 34)),
    1: ("bicycle", "Bicycle", (212, 182, 6)),
    2: ("car", "Car", (246, 130, 59)),
    3: ("motorcycle", "Motorcycle", (11, 158, 245)),
    5: ("bus", "Bus", (247, 85, 168)),
    7: ("truck", "Truck", (68, 68, 239)),
}

DEFAULT_CONF = 0.25
MIN_CONF = 0.05
MAX_CONF = 0.95
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}
