import re   #Dosya isimleri üzerinde düzenleme yapar.
from pathlib import Path  #	Klasör ve dosyaları bulur.

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATA = Path("dataset_B_Eye_Images")  # göz klasörlerinin bulunduğu yer

X, y, groups = [], [], []   #x=hog özelliklerini tutar,y=görüntü sınıf etketini tutar
for path in sorted(DATA.rglob("*.jpg")):  #groups=görüntünün hangi kişiye ait olduğunu
    #etiket yapılır
    folder = path.parent.name.lower()
    if "closed" in folder:
        label = 1
    elif "open" in folder:
        label = 0
    else:
        continue
        #görüntünün okunması
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    img = cv2.resize(img, (24, 24))
    X.append(hog(img, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2)))
    y.append(label)
    # Aynı kişinin görüntüleri aynı grupta kalsın
    name = re.sub(r"_[LR]$", "", path.stem)
    groups.append(re.sub(r"_\d{4}$", "", name))

if not X:
    raise SystemExit("Görüntü bulunamadı. DATA yolunu kontrol et.")

X, y, groups = np.array(X), np.array(y), np.array(groups)
print("Görüntü:", len(y), "Kapalı:", y.sum(), "Grup:", len(set(groups)))

splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train, test = next(splitter.split(X, y, groups))  #Kod beş parçanın tamamını kullanarak beş ayrı eğitim yapmıyor; yalnızca ilk bölmeyi kullanıyor.

#iki makine öğrenmesi algoritmasını tanımlar
models = {
    "svm": make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=42)),
    "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1),
}
#moddellerin eğitilmesi ve test edilmesi
for name, model in models.items():
    model.fit(X[train], y[train])
    pred = model.predict(X[test])
    print(f"\n=== {name} ===")
    print(classification_report(y[test], pred, target_names=["acik", "kapali"], digits=3))
    print(confusion_matrix(y[test], pred)) #Modelin doğru ve yanlış sınıflandırmalarını gösterir.
    joblib.dump(model, f"{name}.joblib")  #eğitilen modeli dosyaya kaydeder.
