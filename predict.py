
import os

# ============================================================
# TENSORFLOW CPU CONFIGURATION
# Must be configured before importing TensorFlow.
# ============================================================

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

import sys
import json
import time
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
CLASS_NAMES_PATH = ROOT / "dataset" / "splits" / "class_names.json"

IMAGE_SIZE = (224, 224)
TOP_K = 3


# ============================================================
# TENSORFLOW CPU SETUP
# ============================================================

try:
    tf.config.set_visible_devices([], "GPU")
    logger.info("GPU disabled. CPU execution enabled.")

except RuntimeError as error:
    logger.warning("GPU configuration warning: %s", error)

try:
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)

except RuntimeError as error:
    logger.warning("Thread configuration warning: %s", error)


# ============================================================
# LOAD MODEL
# ============================================================

def load_model_and_classes():

    logger.info("Loading AgroVision AI model...")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    start_time = time.perf_counter()

    loaded_model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(
        CLASS_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        loaded_classes = json.load(file)

    if not isinstance(loaded_classes, list) or not loaded_classes:
        raise ValueError("Invalid class_names.json format.")

    if loaded_model.output_shape[-1] != len(loaded_classes):
        raise ValueError(
            "Model output count does not match class names."
        )

    logger.info(
        "Model loaded successfully in %.2f seconds.",
        time.perf_counter() - start_time
    )

    logger.info(
        "Number of disease classes: %d",
        len(loaded_classes)
    )

    logger.info(
        "TensorFlow version: %s",
        tf.__version__
    )

    logger.info(
        "Available devices: %s",
        tf.config.list_logical_devices()
    )

    return loaded_model, loaded_classes


model, class_names = load_model_and_classes()


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    logger.info("Processing image: %s", image_path.name)

    image = load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    image_array = img_to_array(image)

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(
        image_array,
        axis=0
    ).astype(np.float32)

    logger.info(
        "Image preprocessing completed. Input shape: %s",
        image_array.shape
    )

    return image_array


# ============================================================
# PREDICTION
# ============================================================

def predict_image(image_path):
    """
    Predict plant disease from an uploaded leaf image.
    Returns predicted class, confidence and top 3 predictions.
    """

    try:

        # ---------------- PREPROCESSING ----------------

        total_start = time.perf_counter()

        image_array = preprocess_image(image_path)

        # ---------------- MODEL INFERENCE ----------------

        logger.info("Starting TensorFlow CPU inference...")

        inference_start = time.perf_counter()

        predictions = model(
            image_array,
            training=False
        )

        # Convert TensorFlow tensor to NumPy
        predictions = np.asarray(predictions)

        inference_duration = (
            time.perf_counter() - inference_start
        )

        logger.info(
            "TensorFlow inference completed in %.2f seconds.",
            inference_duration
        )

        # ---------------- OUTPUT VALIDATION ----------------

        if predictions.ndim != 2:
            raise ValueError(
                f"Unexpected prediction shape: {predictions.shape}"
            )

        predictions = predictions[0]

        if predictions.size != len(class_names):
            raise ValueError(
                "Prediction output does not match class names."
            )

        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                "Model returned invalid prediction values."
            )

        # ---------------- RESULT ----------------

        predicted_index = int(np.argmax(predictions))

        predicted_class = class_names[predicted_index]

        confidence = float(
            predictions[predicted_index]
        ) * 100

        # Top 3 predictions
        top_indices = np.argsort(predictions)[-TOP_K:][::-1]

        top_predictions = []

        for index in top_indices:

            top_predictions.append({
                "class": class_names[int(index)],
                "confidence": round(
                    float(predictions[index]) * 100,
                    2
                )
            })

        total_duration = time.perf_counter() - total_start

        logger.info(
            "Prediction completed: %s (%.2f%%)",
            predicted_class,
            confidence
        )

        logger.info(
            "Total prediction time: %.2f seconds.",
            total_duration
        )

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2),
            "top_predictions": top_predictions
        }

    except Exception:

        logger.exception("AgroVision AI prediction failed.")

        raise


# ============================================================
# TERMINAL TESTING
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("Usage: python predict.py <image_path>")

        sys.exit(1)

    try:

        result = predict_image(sys.argv[1])

        print("\n" + "=" * 55)
        print("          AGROVISION AI - PREDICTION")
        print("=" * 55)

        print(
            "\nPredicted Disease:",
            result["predicted_class"]
        )

        print(
            "Confidence:",
            f'{result["confidence"]}%'
        )

        print("\nTop 3 Predictions:")

        for item in result["top_predictions"]:

            print(
                f'{item["class"]}: '
                f'{item["confidence"]}%'
            )

        print("\nPrediction completed successfully!")

    except Exception:

        logger.exception("Terminal prediction failed.")

        sys.exit(1)
