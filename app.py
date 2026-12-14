"""내 심장 미리체크 - Streamlit 앱 (담당: 인병진)
실행: streamlit run app.py   (같은 폴더에 model.npz 필요)
"""
import numpy as np
import streamlit as st

DISCLAIMER = "이 결과는 진단이 아닌 참고용입니다. 증상이 있거나 걱정되면 의료진과 상담하세요."


# ---------------- 모델 (npz 가중치로 Dense 신경망 계산) ----------------
@st.cache_resource
def load_model(path="model.npz"):
    return np.load(path)


def predict_risk(m, values):
    """values: [나이, 성별, 키, 몸무게, 수축기, 이완기, 콜레스테롤, 혈당, 흡연, 음주, 활동] → 위험도(%)"""
    x = (np.array(values, dtype="float32") - m["mean"]) / m["scale"]
    h1 = np.maximum(0, x @ m["W1"] + m["b1"])
    h2 = np.maximum(0, h1 @ m["W2"] + m["b2"])
    z = (h2 @ m["W3"] + m["b3"]).item()
    return 100.0 / (1.0 + np.exp(-z))


# ---------------- 안전장치: 입력 검사 ----------------
def validate(age, height, weight, sbp, dbp):
    errors = []
    if not 18 <= age <= 100:
        errors.append("나이는 18~100세 사이로 입력해 주세요.")
    if not 120 <= height <= 220:
        errors.append("키는 120~220cm 사이로 입력해 주세요.")
    if not 30 <= weight <= 200:
        errors.append("몸무게는 30~200kg 사이로 입력해 주세요.")
    if not 70 <= sbp <= 250:
        errors.append("수축기 혈압은 70~250 사이로 입력해 주세요.")
    if not 40 <= dbp <= 150:
        errors.append("이완기 혈압은 40~150 사이로 입력해 주세요.")
    if sbp <= dbp:
        errors.append("입력 오류: 수축기 혈압은 이완기 혈압보다 커야 합니다.")
    return errors


# ---------------- 안전장치: 단계 나누기 ----------------
def get_level(risk):
    if risk < 40:
        return ("낮음", "#2e9e5b",
                "현재 입력 기준 위험도가 낮게 나왔습니다. 그래도 안전하다는 뜻은 아니니 정기 건강검진을 유지하세요.")
    if risk <= 60:
        return ("보통 · 재검사 권장", "#f08c00",
                "애매한 구간입니다. 안정 상태에서 혈압을 다시 재고, 최근 검진 수치를 확인한 뒤 다시 입력해 보세요.")
    return ("높음 · 진료 권장", "#d9363e",
            "가까운 시일 내 진료를 권합니다.")


def main():
    st.set_page_config(page_title="내 심장 미리체크", page_icon="❤️")
    st.title("❤️ 내 심장 미리체크")
    st.caption(DISCLAIMER)          # 제목 바로 아래 안내 문구

    st.write("건강검진 수치 11개를 입력하면 심혈관질환 위험도(%)를 알려 드립니다.")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("나이 (세)", 0, 200, 50, 1)
        gender = st.selectbox("성별", ["여성", "남성"])
        height = st.number_input("키 (cm)", 0, 400, 165, 1)
        weight = st.number_input("몸무게 (kg)", 1, 500, 65, 1)
        sbp = st.number_input("수축기 혈압 (높은 쪽)", 0, 400, 120, 1)
        dbp = st.number_input("이완기 혈압 (낮은 쪽)", 0, 300, 80, 1)
    with col2:
        chol = st.selectbox("콜레스테롤 단계", [1, 2, 3],
                            format_func=lambda v: {1: "1 (정상)", 2: "2 (정상 이상)", 3: "3 (매우 높음)"}[v])
        gluc = st.selectbox("혈당 단계", [1, 2, 3],
                            format_func=lambda v: {1: "1 (정상)", 2: "2 (정상 이상)", 3: "3 (매우 높음)"}[v])
        smoke = st.selectbox("흡연 여부", ["아니오", "예"])
        alco = st.selectbox("음주 여부", ["아니오", "예"])
        active = st.selectbox("신체활동 여부", ["예", "아니오"])

    if height > 0:
        st.info(f"BMI(체질량지수): {weight / ((height / 100) ** 2):.1f}")

    if st.button("위험도 확인", type="primary"):
        errors = validate(age, height, weight, sbp, dbp)
        if errors:                                   # 범위 밖·엉뚱한 입력 → 예측하지 않음
            for e in errors:
                st.error(e)
        else:
            values = [age, 2 if gender == "남성" else 1, height, weight, sbp, dbp,
                      chol, gluc, int(smoke == "예"), int(alco == "예"), int(active == "예")]
            risk = predict_risk(load_model(), values)
            label, color, msg = get_level(risk)

            st.markdown(f"<h1 style='text-align:center'>{risk:.1f}%</h1>", unsafe_allow_html=True)
            st.progress(min(int(round(risk)), 100))
            st.markdown(
                f"<div style='background:{color};color:white;padding:16px;border-radius:10px;"
                f"text-align:center;font-size:20px;font-weight:bold'>{label}</div>",
                unsafe_allow_html=True)
            st.write("")
            st.write(msg)
            st.caption(DISCLAIMER)          # 결과 화면 아래 안내 문구


if __name__ == "__main__":
    main()
