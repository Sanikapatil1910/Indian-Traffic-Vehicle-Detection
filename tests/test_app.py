"""API tests. The last test runs the real YOLOv8 model."""
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app import create_app  # noqa: E402
from detector import draw_detections, summarise  # noqa: E402


@pytest.fixture
def client():
    return create_app().test_client()


def png_bytes():
    return cv2.imencode(".png", np.zeros((240, 320, 3), np.uint8))[1].tobytes()


def post(client, data=None, name="a.png", **fields):
    form = dict(fields)
    if data is not None:
        form["image"] = (io.BytesIO(data), name)
    return client.post("/api/detect", data=form, content_type="multipart/form-data")


def test_pages_are_served(client):
    for url in ("/", "/css/style.css", "/js/app.js", "/api/health"):
        assert client.get(url).status_code == 200


@pytest.mark.parametrize("data", [None, b"", b"not an image"])
def test_bad_uploads(client, data):
    response = post(client, data)
    assert response.status_code == 400 and response.json["error"]


@pytest.mark.parametrize("value", ["abc", "nan", "2", "-1"])
def test_bad_confidence(client, value):
    assert post(client, png_bytes(), confidence=value).status_code == 400


def test_too_large(client):
    assert post(client, b"0" * (11 * 1024 * 1024)).status_code == 413


def test_summary_and_drawing():
    detections = [
        {"class_id": 2, "class": "car", "label": "Car", "confidence": 0.9, "box": [1, 1, 50, 50]},
        {"class_id": 0, "class": "pedestrian", "label": "Pedestrian", "confidence": 0.5, "box": [60, 60, 90, 120]},
    ]
    summary = summarise(detections)
    assert summary["total_objects"] == 2 and summary["total_vehicles"] == 1
    assert summary["confidence"]["average"] == pytest.approx(0.7)
    assert summarise([])["confidence"] is None
    blank = np.zeros((200, 200, 3), np.uint8)
    assert draw_detections(blank, detections).any() and not blank.any()


def test_real_model_detection(client):
    pytest.importorskip("ultralytics")
    response = post(client, png_bytes())
    assert response.status_code == 200, response.json
    assert response.json["image"].startswith("data:image/jpeg;base64,")
