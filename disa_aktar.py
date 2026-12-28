import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog

model = joblib.load("xgboost.joblib")
model.get_booster().save_model("model.json")

# Telefondaki hesabin Python ile ayni oldugunu kontrol icin ornekler
files = sorted(Path("dataset_B_Eye_Images").rglob("*.jpg"))[::250]
samples = []
for path in files:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (24, 24))  #BÜTÜN GÖRÜNTÜLER 24x24 boyutuna yeniden boyutlandırılır
    feat = hog(img, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))
    samples.append({
        "pixels": img.flatten().tolist(),
        "hog": feat.tolist(),
        "p": float(model.predict_proba([feat])[0][1]),
    })

Path("test.json").write_text(json.dumps(samples))  #Bu satır oluşturulan örnekleri JSON formatında test.json dosyasına kaydeder.
print("Tamam: model.json ve test.json olusturuldu,", len(samples), "ornek")
