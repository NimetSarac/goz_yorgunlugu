import time
import urllib.request
from collections import deque  #deque, Python'da çift taraflı kuyruk veri yapısıdır.
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from skimage.feature import hog  #Görüntüden HOG öznitelikleri çıkarır.

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
task = Path("face_landmarker.task")
if not task.exists():
    print("Yuz modeli indiriliyor...")
    urllib.request.urlretrieve(MODEL_URL, task)

#MediaPipe'a hangi modeli kullanacağını ve nasıl çalışacağını söylüyoruz
model = joblib.load("xgboost.joblib")
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_buffer=task.read_bytes()),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
)

#gözün kapalı olma olasılığını hesaplayan fonksiyon
def closed_probability(gray, a, b):
    """Gozun iki kosesinden kare kirpar, kapali olma olasiligini dondurur."""
    cx, cy = (a + b) / 2
    half = int(np.linalg.norm(a - b) * 0.75)
    x, y = int(cx) - half, int(cy) - half
    if half < 6 or x < 0 or y < 0 or x + 2 * half > gray.shape[1] or y + 2 * half > gray.shape[0]:
        return None
    eye = cv2.resize(gray[y:y + 2 * half, x:x + 2 * half], (24, 24))
    feat = hog(eye, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))
    return float(model.predict_proba([feat])[0][1])   #324 özniteliği XGBoost modeline gönderir ve ikinci sınıfın olasılığını döndürür.


cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise SystemExit("Kamera acilamadi.")

start = time.monotonic()
low_since = None
closed_since = None
blinks = 0
frames = deque()       # (zaman, goz kapali mi)
blink_times = deque()

#yüz algılayıcı oluşturma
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
        if result.face_landmarks:  #yüz noktalarını bulup buladığını kontrol etme
            h, w = gray.shape
            points = result.face_landmarks[0]
            probs = []
            for i, j in [(33, 133), (362, 263)]:
                a = np.array([points[i].x * w, points[i].y * h])
                b = np.array([points[j].x * w, points[j].y * h])
                p = closed_probability(gray, a, b)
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
                blink_times.append(time.monotonic())
            closed_since = None

        cv2.putText(frame, f"Kirpma: {blinks}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if low_since and time.monotonic() - low_since > 2:
            cv2.putText(frame, "Isigi veya kamera acisini duzeltin", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Son 60 saniyenin olcumleri (yalnizca guvenilir kareler)
        now = time.monotonic()
        if p_closed is not None and confidence >= 0.70:
            frames.append((now, p_closed > 0.5))
        while frames and now - frames[0][0] > 60:
            frames.popleft()
        while blink_times and now - blink_times[0] > 60:
            blink_times.popleft()

        if now - start < 60:
            info, warn = f"Olcum: {int(now - start)}/60 sn", ""
        elif len(frames) < 300:
            info, warn = "Yeterli veri yok", ""
        else:   #PERCLOS değerini hesaplar.
            perclos = sum(c for _, c in frames) / len(frames)  #sum() kapalı göz karelerini sayar
            rate = len(blink_times)  #göz kırpma sayısı
            info = f"Dakikada kirpma: {rate}  PERCLOS: %{perclos * 100:.0f}"
          
            warn = "Mola ver, uzaga bak" if rate < 8 or perclos > 0.15 else ""

        cv2.putText(frame, info, (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, warn, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Goz testi (cikis: q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cam.release()
cv2.destroyAllWindows()
