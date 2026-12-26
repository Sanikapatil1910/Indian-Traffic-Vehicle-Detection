"""Flask server: serves the dashboard and the detection API."""
import base64
import io
import logging
import math
import os
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from werkzeug.exceptions import HTTPException

import config
from detector import ModelError, TrafficDetector, draw_detections, summarise

log = logging.getLogger("traffic")


class InputError(ValueError):
    """A problem with what the client sent."""


def read_image(file_storage):
    """Validate an upload and decode it to a BGR array."""
    if file_storage is None or not file_storage.filename:
        raise InputError("No image file was provided.")
    data = file_storage.read()
    if not data:
        raise InputError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt, (width, height) = probe.format, probe.size
    except Exception as exc:
        raise InputError("The file is not a readable image.") from exc
    if fmt not in config.ALLOWED_FORMATS:
        raise InputError("Unsupported format. Use JPG, PNG, WEBP or BMP.")
    if width * height > config.MAX_PIXELS:
        raise InputError("Image resolution is too large (limit: 40 megapixels).")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InputError("The image appears to be damaged and could not be decoded.")
    return image


def read_conf(raw):
    if raw in (None, ""):
        return config.DEFAULT_CONF
    try:
        value = float(raw)
    except ValueError as exc:
        raise InputError("Confidence threshold must be a number.") from exc
    if not math.isfinite(value) or not config.MIN_CONF <= value <= config.MAX_CONF:
        raise InputError(
            f"Confidence threshold must be between {config.MIN_CONF} and {config.MAX_CONF}."
        )
    return value


def create_app(detector=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    detector = detector or TrafficDetector()

    @app.get("/")
    def index():
        return send_from_directory(config.FRONTEND_DIR, "index.html")

    @app.get("/<any(css, js):folder>/<path:name>")
    def assets(folder, name):
        return send_from_directory(config.FRONTEND_DIR / folder, name)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model=config.MODEL_PATH.name, model_loaded=detector.loaded)

    @app.post("/api/detect")
    def detect():
        image = read_image(request.files.get("image"))
        conf = read_conf(request.form.get("confidence"))

        start = time.perf_counter()
        detections = detector.detect(image, conf)
        elapsed_ms = (time.perf_counter() - start) * 1000

        ok, buffer = cv2.imencode(
            ".jpg", draw_detections(image, detections), [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        if not ok:
            raise RuntimeError("Could not encode the processed image.")
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")

        return jsonify(
            image=f"data:image/jpeg;base64,{encoded}",
            detections=detections,
            summary=summarise(detections),
            width=image.shape[1],
            height=image.shape[0],
            inference_ms=round(elapsed_ms, 1),
            confidence_threshold=conf,
        )

    @app.errorhandler(InputError)
    def bad_input(exc):
        return jsonify(error=str(exc)), 400

    @app.errorhandler(ModelError)
    def model_failed(exc):
        log.error("%s", exc)
        return jsonify(error="The model could not be loaded. Check the server terminal."), 503

    @app.errorhandler(HTTPException)
    def http_error(exc):
        message = "File is too large (limit: 10 MB)." if exc.code == 413 else exc.description
        return jsonify(error=message), exc.code

    @app.errorhandler(Exception)
    def unexpected(exc):
        log.exception("Unhandled error")
        return jsonify(error="Detection failed. Check the server terminal for details."), 500

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    port = int(os.environ.get("PORT", 5000))
    log.info("Open http://127.0.0.1:%d in your browser", port)
    create_app().run(host="127.0.0.1", port=port, debug=False)
