
import numpy as np
import pandas as pd
import mediapipe as mp
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_shape_model.pkl"
LANDMARKER_PATH = BASE_DIR / "models" / "face_landmarker.task"

# Load the trained model safely
MODEL_LOAD_ERROR = None

try:
    face_model = joblib.load(MODEL_PATH)
except Exception as e:
    face_model = None
    MODEL_LOAD_ERROR = repr(e)
    print("FACE MODEL LOADING ERROR:", MODEL_LOAD_ERROR)


def extract_facial_features(landmarks, width, height):

    points = np.array([
        [lm.x * width, lm.y * height]
        for lm in landmarks
    ])

    def distance(a, b):
        return np.linalg.norm(points[a] - points[b])

    forehead = distance(103, 332)
    cheekbone = distance(234, 454)
    jaw = distance(172, 397)
    length = distance(10, 152)

    if cheekbone == 0:
        raise ValueError("Could not measure cheekbone width.")

    features = {
        "forehead_width": forehead,
        "cheekbone_width": cheekbone,
        "jaw_width": jaw,
        "face_length": length,
        "face_length_to_cheekbone": length / cheekbone,
        "forehead_to_cheekbone": forehead / cheekbone,
        "jaw_to_cheekbone": jaw / cheekbone
    }

    feature_order = [
        "forehead_width",
        "cheekbone_width",
        "jaw_width",
        "face_length",
        "face_length_to_cheekbone",
        "forehead_to_cheekbone",
        "jaw_to_cheekbone"
    ]

    return pd.DataFrame([features])[feature_order]


def predict_face_shape(image_array):

    if face_model is None:
        raise RuntimeError(
            f"Face model could not load: {MODEL_LOAD_ERROR}"
        )

    if not LANDMARKER_PATH.exists():
        raise FileNotFoundError(
            f"Face landmarker file not found: {LANDMARKER_PATH}"
        )

    height, width = image_array.shape[:2]

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(image_array)
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARKER_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1
    )

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None

    landmarks = result.face_landmarks[0]

    features = extract_facial_features(
        landmarks, width, height
    )

    prediction = face_model.predict(features)[0]

    class_names = {
        0: "Heart",
        1: "Oblong",
        2: "Oval",
        3: "Round",
        4: "Square"
    }

    return class_names.get(int(prediction), str(prediction))
