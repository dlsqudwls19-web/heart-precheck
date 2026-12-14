# 내 심장 미리체크 ❤️

건강검진 수치 11개를 입력하면 심혈관질환 위험도(%)와 단계(낮음 · 보통 · 높음)를 알려 주는 **참고용** 앱입니다.
의료인공지능실무 PBL 프로젝트 (팀 꾸꾸냥: 제갈준, 인병진)

> 이 결과는 진단이 아닌 참고용입니다. 증상이 있거나 걱정되면 의료진과 상담하세요.

## 배포 주소
https://(배포 후 주소 입력).streamlit.app

## 주요 기능
- 나이·성별·키·몸무게·수축기/이완기 혈압·콜레스테롤 단계·혈당 단계·흡연·음주·신체활동 11개 입력
- 위험도(%)를 큰 숫자와 게이지로 표시, 낮음(초록) · 보통(주황) · 높음(빨강) 단계와 안내 문구
- 안전장치: 40~60% 재검사 권장, 참고용 문구 상시 표시, 범위 밖·수축기≤이완기 입력 시 예측하지 않음

## 데이터와 모델
- 데이터: [Cardiovascular Disease dataset (Kaggle)](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset), 70,000명
- 모델: Dense(32) → Dense(16) → 시그모이드 1개 (입력 11개 표준화)
- 성능: 정확도 ○○% · 재현율 ○○% (평가용 20% 기준)  ← 학습 후 수정

## 파일 설명
- `app.py` : Streamlit 앱
- `model.npz` : 앱이 사용하는 학습된 가중치
- `model.keras` : 학습된 Keras 모델 원본
- `train_model.py` : Colab 학습 코드
- `requirements.txt` : 배포에 필요한 패키지

## 실행 방법
```
pip install -r requirements.txt
streamlit run app.py
```
