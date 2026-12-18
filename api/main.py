
"""FastAPI backend for the Intelligent Waste Classification System."""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.staticfiles import StaticFiles
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "results_mobilenetv2_finetuned"
    / "best_model.keras"
)

IMAGE_HEIGHT = 192
IMAGE_WIDTH = 256
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once when the API starts."""
    global model

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    print("Loading fine-tuned MobileNetV2 model...")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )
    print("Model loaded successfully.")

    yield

    model = None


app = FastAPI(
    title="Intelligent Waste Classification API",
    description="Classifies waste images into six categories.",
    version="1.0.0",
    lifespan=lifespan,
)


def preprocess_image(image_bytes: bytes) -> tf.Tensor:
    """Apply the same image preprocessing used during training."""
    try:
        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False,
        )
    except (tf.errors.InvalidArgumentError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image file.",
        ) from error

    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(
        image,
        [IMAGE_HEIGHT, IMAGE_WIDTH],
    )
    image = tf.ensure_shape(
        image,
        [IMAGE_HEIGHT, IMAGE_WIDTH, 3],
    )

    return tf.expand_dims(image, axis=0)


@app.get("/")
async def root():
    """API welcome endpoint."""
    return {
        "message": "Intelligent Waste Classification API is running.",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    """Check whether the API and model are ready."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Classify an uploaded waste image."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="The classification model is not loaded.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image.",
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB.",
        )

    image_tensor = preprocess_image(image_bytes)

    try:
        predictions = model.predict(
            image_tensor,
            verbose=0,
        )[0]
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Image prediction failed.",
        ) from error

    if predictions.shape != (len(CLASS_NAMES),):
        raise HTTPException(
            status_code=500,
            detail="Unexpected model output shape.",
        )

    predicted_index = int(np.argmax(predictions))

    class_scores = {
        CLASS_NAMES[index]: round(float(predictions[index]) * 100, 2)
        for index in range(len(CLASS_NAMES))
    }

    return {
        "filename": file.filename,
        "predicted_class": CLASS_NAMES[predicted_index],
        "confidence": round(
            float(predictions[predicted_index]) * 100,
            2,
        ),
        "class_scores": class_scores,
    }
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app.mount(
    "/app",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend",
)