import time
import urllib.request
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from skimage.feature import hog

#Modelleri hazırlama
# Yüz modelinin internet adresi
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
task = Path("face_landmarker.task")
if not task.exists():
    print("Yuz modeli indiriliyor...")
    urllib.request.urlretrieve(MODEL_URL, task)

model = joblib.load("xgboost.joblib")
options = mp.tasks.vision.FaceLandmarkerOptions(   # Yüz bulucunun ayarları
    base_options=mp.tasks.BaseOptions(model_asset_buffer=task.read_bytes()),   # Model dosyası
    running_mode=mp.tasks.vision.RunningMode.VIDEO,  # Video modunda çalış
)

#Gözün kapalı olma olasılığı
def closed_probability(gray, a, b):
    """Gozun iki kosesinden kare kirpar, kapali olma olasiligini dondurur."""
    cx, cy = (a + b) / 2
    half = int(np.linalg.norm(a - b) * 0.75)
    x, y = int(cx) - half, int(cy) - half
    
     # Göz çok küçükse veya kare görüntüden taşıyorsa vazgeç
    if half < 6 or x < 0 or y < 0 or x + 2 * half > gray.shape[1] or y + 2 * half > gray.shape[0]:
        return None
    eye = cv2.resize(gray[y:y + 2 * half, x:x + 2 * half], (24, 24))
    feat = hog(eye, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))
    return float(model.predict_proba([feat])[0][1])

#Kamerayı açma
     cam = cv2.VideoCapture(0)           # 0: bilgisayarın ilk kamerası
    if not cam.isOpened():                     # Açılmadıysa
       raise SystemExit("Kamera acilamadi.")  # Programı durdur

    start = time.monotonic()   # Başlangıç zamanı
    low_since = None           # Güvenin ne zamandan beri düşük olduğu

with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:  #yüz bulucuyu başlatma
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        #yüz noktalarını bulma
        result = detector.detect_for_video(image, int((time.monotonic() - start) * 1000))

        text, confidence = "Yuz bulunamadi", 0.0
        if result.face_landmarks:
            h, w = gray.shape
            points = result.face_landmarks[0]
            probs = []
            for i, j in [(33, 133), (362, 263)]:  #mp yüz noktalarının indeksleri
                a = np.array([points[i].x * w, points[i].y * h])  #h dikey kordinatları piksele dönüştürme
                b = np.array([points[j].x * w, points[j].y * h])  #w yatay kordinatları piksele dönüştürme
                p = closed_probability(gray, a, b)  #gözün kapalı olma olasılığı
                if p is not None:
                    probs.append(p)
            if probs:
                p = float(np.mean(probs))
                confidence = max(p, 1 - p)   #gözün kapalı olma olasılığı
                text = f"{'KAPALI' if p > 0.5 else 'ACIK'}  guven: {confidence:.2f}"

        # Guven 2 saniye boyunca dusuk kalirsa uyar
        #uyarı ekranı
       
        if confidence < 0.70:
            low_since = low_since or time.monotonic()
        else:
            low_since = None

        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)  #görüntü üzerine yazılacak yazının özellikleri
        if low_since and time.monotonic() - low_since > 2:
            cv2.putText(frame, "Isigi veya kamera acisini duzeltin", (20, 80),  #uyarı yazısı
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Goz testi (cikis: q)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cam.release()   #kamera kullanımı bırakılır
cv2.destroyAllWindows() #görüntü penceresini kapatır
