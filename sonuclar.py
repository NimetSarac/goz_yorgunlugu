import platform, re, time
from pathlib import Path

import cv2, joblib, matplotlib, numpy as np, sklearn, skimage, xgboost
matplotlib.use("Agg") #Agg, grafiklerin ekranda ayrı bir pencere açılmadan dosyaya kaydedilmesini sağlar.
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

OUT = Path("sonuclar"); OUT.mkdir(exist_ok=True)
lines = []
def log(*a):
    text = " ".join(str(v) for v in a); print(text, flush=True); lines.append(text)
    (OUT / "sonuclar.txt").write_text("\n".join(lines), encoding="utf-8")
#Grafik kaydetme fonksiyonu
def save(name):
    plt.tight_layout(); plt.savefig(OUT / name, dpi=150); plt.close()
#hog özelliklerin çıkarılması
def features(img):
    return hog(img, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2))

images, X, y, groups = [], [], [], []
for path in sorted(Path("dataset_B_Eye_Images").rglob("*.jpg")):  #Veri setindeki bütün JPG görüntüleri bulunur ve tek tek işlenir.
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (24, 24))
    images.append(img); X.append(features(img))
    y.append(int("closed" in path.parent.name.lower()))
    groups.append(re.sub(r"_\d{4}$", "", re.sub(r"_[LR]$", "", path.stem)))
images, X, y, groups = map(np.array, (images, X, y, groups)) #listeler dizeye dönüştürülür

#Eğitim ve test verilerinin ayrılması
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(cv.split(X, y, groups))
log("Python", platform.python_version(), "| sklearn", sklearn.__version__, "| xgboost", xgboost.__version__,
    "| skimage", skimage.__version__, "| opencv", cv2.__version__) #sitem bilgilerini kaydetme
log("Islemci:", platform.processor())
log(f"Ornek {len(y)} | ozellik {X.shape[1]} | acik {(y == 0).sum()} | kapali {(y == 1).sum()}")
log(f"Egitim {len(tr)} | test {len(te)}")

# EDA (yalnizca egitim kumesi) keşifsel veri analizi
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for i, name in enumerate(["Ortalama acik goz", "Ortalama kapali goz"]):
    ax[i].imshow(images[tr][y[tr] == i].mean(0), cmap="gray"); ax[i].set_title(name); ax[i].axis("off")

#Görüntü parlaklıklarının karşılaştırılması
for i, name in enumerate(["acik", "kapali"]):
    ax[2].hist(images[tr][y[tr] == i].mean((1, 2)), bins=30, alpha=.6, label=name)
ax[2].set(xlabel="Ortalama parlaklik (0-255)", ylabel="Goruntu sayisi"); ax[2].legend(); save("1_eda.png")
corr = np.abs(np.corrcoef(X[tr].T)); np.fill_diagonal(corr, 0) #Bu satır eğitim verisindeki HOG özelliklerinin korelasyonunu hesaplar.
log(f"Egitim: kapali orani {y[tr].mean():.3f} | eksik deger {np.isnan(X[tr]).sum()} | |r|>0.8 cift sayisi {(corr > .8).sum() // 2}")

#Modellerin tanımlanması
models = {
    "Dummy": (DummyClassifier(strategy="most_frequent"), {}),
    "SVM": (Pipeline([("olcek", StandardScaler()), ("model", SVC(random_state=42))]),
            {"model__C": [1, 10], "model__gamma": ["scale", 0.001]}),
    "XGBoost": (XGBClassifier(random_state=42, learning_rate=0.1),
                {"max_depth": [3, 4], "n_estimators": [150, 300]}),
}

#GridSearchCV ile model karşılaştırması
found = {} #boş sözlük
log("\nMODEL KARSILASTIRMA (5 katli gruplu CV, olcut: F1 kapali)")
for name, (model, grid) in models.items():
    #GridSearchCV, farklı parametre kombinasyonlarını deneyerek en başarılı ayarı bulur.
    s = GridSearchCV(model, grid, cv=cv, scoring="f1", return_train_score=True)
   #modelin eğitilmesi
    s.fit(X[tr], y[tr], groups=groups[tr]); found[name] = s
    r, i = s.cv_results_, s.best_index_
    log(f"{name}: CV {r['mean_test_score'][i]:.3f} +- {r['std_test_score'][i]:.3f} | egitim {r['mean_train_score'][i]:.3f}"
        f" | arama {grid} | secilen {s.best_params_} | son egitim {s.refit_time_:.1f} sn")

best = max(found, key=lambda n: found[n].best_score_)
model = found[best].best_estimator_  #Seçilen modelin en iyi parametrelerle eğitilmiş hâli alınır.
pred = model.predict(X[te]) #model test görüntülerini sınıflandırır.
score = model.decision_function(X[te]) if best == "SVM" else model.predict_proba(X[te])[:, 1]
rng = np.random.default_rng(42) #Rastgele sayı üreticisi oluşturulur
ids = np.unique(groups[te]); where = {g: np.where(groups[te] == g)[0] for g in ids}
boot = [] #F1-score sonuçlarının tutulacağı liste oluşturulur.
for _ in range(1000):
    idx = np.concatenate([where[g] for g in rng.choice(ids, len(ids))])
    boot.append(f1_score(y[te][idx], pred[idx]))
log(f"\nSECILEN: {best}")
log(f"Test F1 {f1_score(y[te], pred):.3f} (%95 GA {np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f})"
    f" | ROC-AUC {roc_auc_score(y[te], score):.3f} | dogruluk {accuracy_score(y[te], pred):.3f}")
#ROC-AUC	Sınıfları ayırt etme performansı

#Dummy modelin karşılaştırılmas
dummy = found["Dummy"].best_estimator_.predict(X[te]) #Dummy model test görüntülerini tahmin eder.
log(f"Dummy test dogruluk {accuracy_score(y[te], dummy):.3f} | F1 {f1_score(y[te], dummy):.3f}")
log(classification_report(y[te], pred, target_names=["acik", "kapali"], digits=3)) #test performansı rapor edilir

#performans grafikleri oluşturulur ve kaydedilir
ConfusionMatrixDisplay.from_predictions(y[te], pred, display_labels=["acik", "kapali"]); save("2_karisiklik.png")
#modelin iki sınıfı birbirinden ayırma başarısını farklı eşik değerlerinde gösterir
RocCurveDisplay.from_predictions(y[te], score); save("3_roc.png")
#Precision ve Recall arasındaki ilişkiyi gösterir.
PrecisionRecallDisplay.from_predictions(y[te], score); save("4_pr.png")

#Öğrenme eğrisinin oluşturulması
sizes, a, b = learning_curve(model, X[tr], y[tr], groups=groups[tr], cv=cv, scoring="f1",
                             shuffle=True, random_state=42, train_sizes=np.linspace(.2, 1, 5))
plt.plot(sizes, a.mean(1), "o-", label="egitim"); plt.plot(sizes, b.mean(1), "o-", label="dogrulama")
plt.xlabel("Egitim ornegi sayisi"); plt.ylabel("F1"); plt.legend(); save("5_ogrenme_egrisi.png") #grafiğin eksenleri belirtilir

wrong = te[pred != y[te]][:8] #Yanlış sınıflandırılan görüntülerin indeksleri alınır
fig, ax = plt.subplots(2, 4, figsize=(8, 4.5))
for a_ in ax.flat: a_.axis("off")
for a_, i in zip(ax.flat, wrong): #yanlış tahmin edilenleri tek tek gösterir
    a_.imshow(images[i], cmap="gray"); a_.set_title("gercek: " + ["acik", "kapali"][y[i]])
save("6_hatalar.png")

# Aciklanabilirlik: her HOG blogu karistirilinca F1 ne kadar duser
base = f1_score(y[te], pred); drop = np.zeros(9) #drop: Dokuz HOG bloğu için performans düşüşlerini tutan boş dizi.
for k in range(9):
    for _ in range(5):
        Z = X[te].copy(); cols = slice(k * 36, (k + 1) * 36)
        Z[:, cols] = Z[rng.permutation(len(Z)), cols]
        drop[k] += (base - f1_score(y[te], model.predict(Z))) / 5
plt.imshow(drop.reshape(3, 3)); plt.colorbar(label="F1 dususu"); plt.title("Goz bolgesi onemi")
plt.xlabel("sutun"); plt.ylabel("satir"); save("7_onem.png")
log("Blok onemi (F1 dususu):", np.round(drop.reshape(3, 3), 3).tolist())

path = OUT / "secilen_model.joblib"; joblib.dump(model, path)
log(f"Model boyutu {path.stat().st_size / 1024:.0f} KB | girdi 324 HOG (float64)"
    f" | yeniden yuklemede ayni tahmin: {np.array_equal(joblib.load(path).predict(X[te]), pred)}")
t = time.perf_counter()
for img in images[te][:200]: model.predict(features(img)[None])
log(f"Bilgisayarda tek goz tahmin suresi {(time.perf_counter() - t) * 5:.2f} ms")
found["XGBoost"].best_estimator_.get_booster().save_model(OUT / "model.json")
log("BITTI")
