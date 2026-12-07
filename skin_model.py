
import numpy as np
import cv2
import mediapipe as mp
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LANDMARKER_PATH = BASE_DIR / "models" / "face_landmarker.task"


def analyze_skin_profile(image_array):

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

    points = np.array([
        [lm.x * width, lm.y * height]
        for lm in landmarks
    ])

    face_width = np.linalg.norm(points[234] - points[454])
    radius = max(3, int(face_width * 0.035))

    cheek_pixels = []

    for landmark_index in [116, 345]:
        x, y = points[landmark_index].astype(int)

        patch = image_array[
            max(0, y-radius):min(height, y+radius),
            max(0, x-radius):min(width, x+radius)
        ]

        if patch.size > 0:
            cheek_pixels.append(patch.reshape(-1, 3))

    if not cheek_pixels:
        return None

    all_pixels = np.vstack(cheek_pixels)

    rgb = np.median(all_pixels, axis=0).astype(np.uint8)

    red, green, blue = [int(v) for v in rgb]

    rgb_float = rgb.astype(np.float32).reshape(1, 1, 3) / 255.0

    lab = cv2.cvtColor(
        rgb_float,
        cv2.COLOR_RGB2LAB
    )[0, 0]

    L, a, b = [float(v) for v in lab]

    if L >= 75:
        skin_tone = "Light"
    elif L >= 60:
        skin_tone = "Light-Medium"
    elif L >= 45:
        skin_tone = "Medium"
    elif L >= 30:
        skin_tone = "Medium-Deep"
    else:
        skin_tone = "Deep"

    if b > 15 and a > 8:
        undertone = "Warm-leaning"
    elif b < 10 and a < 8:
        undertone = "Cool-leaning"
    else:
        undertone = "Neutral or mixed"

    return {
        "skin_tone": skin_tone,
        "undertone": undertone,
        "rgb": (red, green, blue),
        "lightness": round(L / 100, 2),
        "lab_a": round(a, 2),
        "lab_b": round(b, 2)
    }
