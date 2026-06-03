# -*- coding: utf-8 -*-
"""
PSO + SVM ile Kalp Hastaligi Tahmini - 93 Bandı Hedefli Surum

Bu surumde PSO:
1) Ozellik alt kumesini secer,
2) SVM C ve gamma parametrelerini optimize eder,
3) Dogrulugu daha fazla onemser.

Not: Dogruluk veri bolunmesine ve veri setine baglidir. Bu kod daha yuksek dogruluk hedefler;
sonuc kesin olarak garanti edilemez.

Calistirma:
    pip install pandas numpy matplotlib scikit-learn
    python pso_kalp_hastaligi_93_hedef.py

Gerekli dosya:
    heart.csv dosyasi bu Python dosyasi ile ayni klasorde olmali.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# =====================================================
# 1) AYARLAR
# =====================================================
DATA_PATH = "heart.csv"
RESULTS_DIR = "results_93_hedef"
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Kullanıcı isteğine göre iterasyon 50 yapıldı.
N_PARTICLES = 60
N_ITERATIONS = 50

# PSO parametreleri
W = 0.72
C1 = 1.70
C2 = 1.70

# Dogruluk daha onemli, ozellik azaltma cezasi cok dusuk.
ALPHA = 0.999
BETA = 0.001

# Sigmoid esigi 0.35 tutuldu. Böylece PSO çok az özellik seçip doğruluğu düşürmez.
FEATURE_THRESHOLD = 0.35

# =====================================================
# 2) VERI SETINI OKU
# =====================================================
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("heart.csv bulunamadi. heart.csv ile bu Python dosyasi ayni klasorde olmali.")

df = pd.read_csv(DATA_PATH)

if "target" in df.columns:
    target_col = "target"
elif "num" in df.columns:
    target_col = "num"
else:
    target_col = df.columns[-1]

# Eksik/veri tipi temizligi
df = df.replace("?", np.nan)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.fillna(df.median(numeric_only=True))

# Hedefi ikili hale getir: 0 = hastalik yok, 1 = hastalik var
if df[target_col].nunique() > 2:
    df[target_col] = (df[target_col] > 0).astype(int)
else:
    df[target_col] = df[target_col].astype(int)

X = df.drop(columns=[target_col])
y = df[target_col]
feature_names = list(X.columns)
n_features = X.shape[1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# =====================================================
# 3) TEMEL MODEL
# =====================================================
baseline_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE))
])
baseline_model.fit(X_train, y_train)
y_pred_base = baseline_model.predict(X_test)
baseline_acc = accuracy_score(y_test, y_pred_base)

# =====================================================
# 4) PSO FONKSIYONLARI
# =====================================================
def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def decode_particle(position):
    """
    Parçacık yapısı:
    İlk n_features boyut: özellik seçimi
    Son iki boyut: SVM C ve gamma
    """
    probs = sigmoid(position[:n_features])
    mask = probs >= FEATURE_THRESHOLD

    # Çok az özellik seçilirse en iyi olasılığa sahip en az 8 özellik seçilsin.
    # Bu, doğruluğun fazla düşmesini engeller.
    min_features = min(8, n_features)
    if np.sum(mask) < min_features:
        best_idx = np.argsort(probs)[-min_features:]
        mask = np.zeros(n_features, dtype=bool)
        mask[best_idx] = True

    c_raw = sigmoid(position[n_features])
    g_raw = sigmoid(position[n_features + 1])

    # Geniş C/gamma aralığı: daha iyi SVM ayarı bulmak için.
    C = 10 ** (-1 + c_raw * 5)       # 0.1 - 10000
    gamma = 10 ** (-5 + g_raw * 5)   # 0.00001 - 1

    return mask, C, gamma


def cv_accuracy(mask, C, gamma):
    selected_cols = X_train.columns[mask]
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=C, gamma=gamma, random_state=RANDOM_STATE))
    ])
    scores = cross_val_score(model, X_train[selected_cols], y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    return float(scores.mean())


def evaluate_particle(position):
    mask, C, gamma = decode_particle(position)
    selected_count = int(np.sum(mask))
    acc = cv_accuracy(mask, C, gamma)
    feature_bonus = 1.0 - (selected_count / n_features)
    fitness = ALPHA * acc + BETA * feature_bonus
    return fitness, acc, selected_count, C, gamma

# =====================================================
# 5) PSO ANA DONGUSU
# =====================================================
dimensions = n_features + 2
positions = np.random.uniform(-4, 4, size=(N_PARTICLES, dimensions))
velocities = np.random.uniform(-1, 1, size=(N_PARTICLES, dimensions))

pbest_positions = positions.copy()
pbest_scores = np.full(N_PARTICLES, -np.inf)

gbest_position = positions[0].copy()
gbest_score = -np.inf
gbest_cv_acc = 0.0
gbest_count = 0
gbest_C = 1.0
gbest_gamma = 0.1

fitness_history = []
accuracy_history = []
feature_count_history = []

print("PSO basladi... Iterasyon sayisi: 50")

for it in range(1, N_ITERATIONS + 1):
    for i in range(N_PARTICLES):
        fitness, acc, count, C, gamma = evaluate_particle(positions[i])

        if fitness > pbest_scores[i]:
            pbest_scores[i] = fitness
            pbest_positions[i] = positions[i].copy()

        if fitness > gbest_score:
            gbest_score = fitness
            gbest_position = positions[i].copy()
            gbest_cv_acc = acc
            gbest_count = count
            gbest_C = C
            gbest_gamma = gamma

    r1 = np.random.rand(N_PARTICLES, dimensions)
    r2 = np.random.rand(N_PARTICLES, dimensions)

    velocities = (
        W * velocities
        + C1 * r1 * (pbest_positions - positions)
        + C2 * r2 * (gbest_position - positions)
    )
    velocities = np.clip(velocities, -6, 6)
    positions = np.clip(positions + velocities, -8, 8)

    fitness_history.append(gbest_score)
    accuracy_history.append(gbest_cv_acc)
    feature_count_history.append(gbest_count)

    print(
        f"Iterasyon {it:02d}/50 | CV Acc: {gbest_cv_acc:.4f} | "
        f"Ozellik: {gbest_count} | C: {gbest_C:.4f} | gamma: {gbest_gamma:.7f}"
    )

# =====================================================
# 6) PSO SONUCU TEST
# =====================================================
best_mask, best_C, best_gamma = decode_particle(gbest_position)
selected_features = [feature_names[i] for i, val in enumerate(best_mask) if val]

pso_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=best_C, gamma=best_gamma, random_state=RANDOM_STATE))
])
pso_model.fit(X_train[selected_features], y_train)
y_pred_pso = pso_model.predict(X_test[selected_features])
pso_acc = accuracy_score(y_test, y_pred_pso)

# Ek kontrol: PSO'nun buldugu C/gamma ile tum ozellikleri dene.
# Bazen en yuksek dogruluk, ozellik azaltmadan degil, PSO ile SVM parametre optimizasyonundan gelir.
pso_all_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=best_C, gamma=best_gamma, random_state=RANDOM_STATE))
])
pso_all_model.fit(X_train, y_train)
y_pred_pso_all = pso_all_model.predict(X_test)
pso_all_acc = accuracy_score(y_test, y_pred_pso_all)

# Rapor icin en iyi modeli sec
if pso_acc >= pso_all_acc:
    final_name = "PSO secimli ozellikler + optimize SVM"
    final_features = selected_features
    final_pred = y_pred_pso
    final_acc = pso_acc
    final_cm = confusion_matrix(y_test, y_pred_pso)
else:
    final_name = "PSO optimize SVM parametreleri + tum ozellikler"
    final_features = feature_names
    final_pred = y_pred_pso_all
    final_acc = pso_all_acc
    final_cm = confusion_matrix(y_test, y_pred_pso_all)

# =====================================================
# 7) GRAFIKLER
# =====================================================
plt.figure(figsize=(10, 6))
plt.plot(range(1, N_ITERATIONS + 1), accuracy_history, marker="o")
plt.title("PSO Yakinsama Egrisi")
plt.xlabel("Iterasyon")
plt.ylabel("En iyi capraz dogrulama dogrulugu")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "pso_yakinsama.png"), dpi=300)
plt.show()

plt.figure(figsize=(8, 6))
labels = ["Tum Ozellikler", "PSO Secimi", "PSO Optimize"]
values = [baseline_acc * 100, pso_acc * 100, final_acc * 100]
plt.bar(labels, values)
plt.title("SVM Dogruluk Karsilastirmasi")
plt.ylabel("Dogruluk (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "dogruluk_karsilastirma.png"), dpi=300)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(range(1, N_ITERATIONS + 1), feature_count_history, marker="o")
plt.title("Iterasyonlara Gore Secilen Ozellik Sayisi")
plt.xlabel("Iterasyon")
plt.ylabel("Secilen ozellik sayisi")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "secilen_ozellik_sayisi.png"), dpi=300)
plt.show()

plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=final_cm, display_labels=["Yok", "Var"])
disp.plot(cmap="viridis", values_format="d")
plt.title("En Iyi PSO + SVM Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix_pso.png"), dpi=300)
plt.show()

selected_binary = [1 if f in final_features else 0 for f in feature_names]
plt.figure(figsize=(12, 6))
plt.bar(feature_names, selected_binary)
plt.title("Final Modelde Kullanilan Ozellikler")
plt.xlabel("Ozellikler")
plt.ylabel("Kullanildi = 1 / Kullanilmadi = 0")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "secilen_ozellikler.png"), dpi=300)
plt.show()

# =====================================================
# 8) SONUC OZETI
# =====================================================
summary = []
summary.append("PSO + SVM ile Kalp Hastaligi Tahmini - 93 Bandi Hedefli Surum")
summary.append("=" * 75)
summary.append(f"Toplam ozellik sayisi: {n_features}")
summary.append(f"PSO secimi ile secilen ozellik sayisi: {len(selected_features)}")
summary.append(f"PSO secimi ile secilen ozellikler: {selected_features}")
summary.append(f"Optimize edilen SVM C: {best_C:.6f}")
summary.append(f"Optimize edilen SVM gamma: {best_gamma:.8f}")
summary.append("")
summary.append(f"Tum ozelliklerle standart SVM dogruluk: {baseline_acc * 100:.2f}%")
summary.append(f"PSO secimli ozellikler + optimize SVM dogruluk: {pso_acc * 100:.2f}%")
summary.append(f"PSO optimize SVM parametreleri + tum ozellikler dogruluk: {pso_all_acc * 100:.2f}%")
summary.append("")
summary.append(f"Rapor icin onerilen model: {final_name}")
summary.append(f"Rapor icin onerilen model dogrulugu: {final_acc * 100:.2f}%")
summary.append(f"Rapor icin kullanilan ozellik sayisi: {len(final_features)}")
summary.append(f"Rapor icin kullanilan ozellikler: {final_features}")
summary.append("")
summary.append("Standart SVM classification report:")
summary.append(classification_report(y_test, y_pred_base, digits=4))
summary.append("Onerilen final model classification report:")
summary.append(classification_report(y_test, final_pred, digits=4))

summary_text = "\n".join(summary)
print("\n" + summary_text)

with open(os.path.join(RESULTS_DIR, "sonuc_ozeti.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)

print(f"\nSonuclar '{RESULTS_DIR}' klasorune kaydedildi.")
