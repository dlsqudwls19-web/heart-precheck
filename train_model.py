# ============================================================
# 내 심장 미리체크 - 모델 학습 코드 (Google Colab에서 실행)
# 담당: 제갈준
# 사용법: 아래 [셀 1]~[셀 5]를 코랩에 칸(셀)별로 나눠 붙여 넣고 위에서부터 실행
# ============================================================

# ---------- [셀 1] 데이터 불러오기 ----------
import numpy as np
import pandas as pd

try:
    # 방법 A: 코랩에서 바로 내려받기 (실패하면 방법 B)
    import kagglehub
    path = kagglehub.dataset_download("sulianova/cardiovascular-disease-dataset")
    df = pd.read_csv(path + "/cardio_train.csv", sep=";")
except Exception as e:
    print("방법 A 실패:", e)
    # 방법 B: Kaggle 사이트에서 cardio_train.csv를 받아 코랩 왼쪽 폴더 아이콘으로 업로드
    df = pd.read_csv("cardio_train.csv", sep=";")

print("원본 데이터 개수:", len(df))
df.head()


# ---------- [셀 2] 전처리 (나이 변환 + 이상치 제거) ----------
df["age"] = df["age"] / 365.25            # 일 → 년

FEATURES = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active"]   # 입력 11개

n0 = len(df)
df = df[(df["age"].between(18, 100))
        & (df["height"].between(120, 220))
        & (df["weight"].between(30, 200))
        & (df["ap_hi"].between(70, 250))
        & (df["ap_lo"].between(40, 150))
        & (df["ap_hi"] > df["ap_lo"])]
print(f"이상치 제거: {n0}명 → {len(df)}명")   # ← 보고서 Ⅱ '이상치 제거 후 ○○명'

X = df[FEATURES].values.astype("float32")
y = df["cardio"].values.astype("float32")


# ---------- [셀 3] 학습용 80% / 평가용 20% 나누기 + 표준화 ----------
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

mean = X_tr.mean(axis=0)
scale = X_tr.std(axis=0)
X_tr = (X_tr - mean) / scale
X_te = (X_te - mean) / scale
print("학습용:", len(X_tr), "평가용:", len(X_te))   # ← 보고서 Ⅱ 개수


# ---------- [셀 4] 모델 만들고 학습: Dense(32) → Dense(16) → 시그모이드 ----------
import tensorflow as tf
from tensorflow import keras

tf.random.set_seed(42)
model = keras.Sequential([
    keras.layers.Input(shape=(11,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.Recall(name="recall")])

EPOCHS = 30                                          # ← 보고서 Ⅱ epoch
model.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=64,
          validation_data=(X_te, y_te), verbose=2)


# ---------- [셀 5] 평가 + 저장 ----------
loss, acc, rec = model.evaluate(X_te, y_te, verbose=0)
baseline = max(y_te.mean(), 1 - y_te.mean())         # 모두 한쪽으로 답했을 때 정확도
print(f"평가 손실 {loss:.4f} | 정확도 {acc*100:.1f}% | 재현율 {rec*100:.1f}%")
print(f"기준선(모두 한쪽으로 답함) 정확도 {baseline*100:.1f}%")
print("목표: 정확도 72% 이상, 재현율 70% 이상")       # ← 보고서 Ⅱ 성능 해석에 사용

# 1) 모델 파일 저장 (GitHub '모델 파일'용)
model.save("model.keras")

# 2) 앱 배포용: 가중치를 npz로 저장 (앱에서 TensorFlow 없이 가볍게 계산)
W = model.get_weights()          # [W1,b1,W2,b2,W3,b3]
np.savez("model.npz", W1=W[0], b1=W[1], W2=W[2], b2=W[3], W3=W[4], b3=W[5],
         mean=mean, scale=scale)

# 코랩 왼쪽 폴더에서 model.keras, model.npz를 내려받기
from google.colab import files
files.download("model.keras")
files.download("model.npz")
