import time
import urllib.request
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from skimage.feature import hog

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
task = Path("face_landmarker.task")
if not task.exists():
    print("Yuz modeli indiriliyor...")
    urllib.request.urlretrieve(MODEL_URL, task)

model = joblib.load("xgboost.joblib")
options = mp.tasks.vision.FaceLandmarkerOptions(  #yüz algılayıcının çalışma seçenekleri
    base_options=mp.tasks.BaseOptions(model_asset_buffer=task.read_bytes()),
    running_mode=mp.tasks.vision.RunningMode.VIDEO, #model video akışında çalışacak
)


def closed_probability(gray, a, b): #a,b köşe koordinatları
    """Gozun iki kosesinden kare kirpar, kapali olma olasiligini dondurur."""
    cx, cy = (a + b) / 2
    half = int(np.linalg.norm(a - b) * 0.75)  #iki köşe arasındaki mesafe
    x, y = int(cx) - half, int(cy) - half
    if half < 6 or x < 0 or y < 0 or x + 2 * half > gray.shape[1] or y + 2 * half > gray.shape[0]:
        return None
    eye = cv2.resize(gray[y:y + 2 * half, x:x + 2 * half], (24, 24))
    feat = hog(eye, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))
    return float(model.predict_proba([feat])[0][1])


cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise SystemExit("Kamera acilamadi.")

start = time.monotonic()
low_since = None   #mdelin düşük olduğu ilk zamanı saklamak için
closed_since = None
blinks = 0

with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(image, int((time.monotonic() - start) * 1000))

        text, confidence, p_closed = "Yuz bulunamadi", 0.0, None
        if result.face_landmarks:
            h, w = gray.shape
            points = result.face_landmarks[0]  #ilk yüzün kordinatları
            probs = []
            for i, j in [(33, 133), (362, 263)]:
                a = np.array([points[i].x * w, points[i].y * h])  #w yatay kordinatları piksele dönüştürme
                b = np.array([points[j].x * w, points[j].y * h])  #h dikey kordinatları piksele dönüştürme
                p = closed_probability(gray, a, b)  #gözün kapalı olma olasılığını hesaplayan fonk
                if p is not None:
                    probs.append(p)
            if probs:
                p = float(np.mean(probs))
                confidence = max(p, 1 - p)
                p_closed = p
                text = f"{'KAPALI' if p > 0.5 else 'ACIK'}  guven: {confidence:.2f}"

        # Tahmin güveninin düşük olup olmadığını kontrol etme
        if confidence < 0.70:
            low_since = low_since or time.monotonic()
        else:
            low_since = None

        # Kirpma: goz kapanip 0.5 saniye icinde tekrar acilirsa
        if p_closed is None:
            closed_since = None  # yuz kaybolursa sayma
        elif p_closed > 0.6:
            closed_since = closed_since or time.monotonic()
        elif p_closed < 0.4 and closed_since:
            if time.monotonic() - closed_since <= 0.5:
                blinks += 1
            closed_since = None


        #Göz kırpma sayısını ekranda gösterme
        cv2.putText(frame, f"Kirpma: {blinks}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)  #(255, 0, 0)-Mavi renk (BGR)
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if low_since and time.monotonic() - low_since > 2:
            cv2.putText(frame, "Isigi veya kamera acisini duzeltin", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Goz testi (cikis: q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cam.release()
cv2.destroyAllWindows()  #OpenCV tarafından açılan bütün görüntü pencerelerini kapatır.
