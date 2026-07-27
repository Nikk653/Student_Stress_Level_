import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import time

st.set_page_config(
    page_title="Student Stress Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

html,body,[class*="css"]{
    font-family:'Segoe UI',sans-serif;
}

.main{
    background:#F4F8FB;
}

.block-container{
    padding-top:1rem;
    padding-bottom:2rem;
}

.hero{
    background:linear-gradient(135deg,#2563EB,#1D4ED8,#4F46E5);
    padding:35px;
    border-radius:22px;
    color:white;
    margin-bottom:25px;
    box-shadow:0px 12px 30px rgba(0,0,0,.20);
}

.hero-layout{
    display:flex;
    align-items:center;
    justify-content:space-between;
    gap:20px;
}

.hero h1{
    font-size:42px;
    margin-bottom:10px;
}

.hero p{
    font-size:18px;
    color:#E5E7EB;
    margin:0;
}

.hero-icon{
    font-size:72px;
    background:rgba(255,255,255,0.18);
    border-radius:50%;
    width:110px;
    height:110px;
    display:flex;
    align-items:center;
    justify-content:center;
    box-shadow:0 10px 24px rgba(0,0,0,0.18);
}

.about-model{
    background:#1E293B;
    color:white;
    padding:16px 18px;
    border-radius:16px;
    margin-bottom:20px;
    border:1px solid #334155;
}

.about-model h3{
    margin:0 0 8px 0;
    color:white;
}

.summary-card{
    background:#f8fafc;
    border:1px solid #e2e8f0;
    border-radius:16px;
    padding:16px;
    margin-bottom:8px;
    min-height:110px;
}

.summary-icon{
    font-size:1.3rem;
    margin-bottom:6px;
}

.summary-title{
    font-weight:700;
    color:#0f172a;
}

.summary-value{
    color:#475569;
    margin-top:4px;
}

.stButton>button{
    width:100%;
    height:58px;
    background:#2563EB;
    color:white;
    font-size:18px;
    font-weight:bold;
    border-radius:14px;
    border:none;
}

.stButton>button:hover{
    background:#1E40AF;
}

</style>
""",unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    model = joblib.load("student_stress_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_assets()

st.markdown("""
<div class="hero">
  <div class="hero-layout">
    <div class="hero-text">
      <h1>🧠 Student Stress Prediction System</h1>
      <p>Predict whether a student is experiencing High Stress or Low Stress using Machine Learning.</p>
    </div>
    <div class="hero-icon">🧠</div>
  </div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.info("""
### 🤖 Algorithm

Logistic Regression
""")

with col2:
    st.info("""
### 🎯 Target

High / Low Stress
""")

with col3:
    st.info("""
### 📊 Features

7 Input Features
""")

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/96/artificial-intelligence.png",
        width=80
    )

    st.title("About")

    st.info("""

Machine Learning Project

Model

Logistic Regression

Features

7

Prediction

Binary Classification

    """)

    st.markdown("---")

    st.subheader("Developer")

    st.write("👨‍💻 Nikhil Kushwah")

    st.write("🎓 B.Tech CSE(AI)")

    st.write("🏫 Student Project")

    st.markdown("---")

    st.success("Ready for Prediction")

st.subheader("📋 Student Information")
st.caption("Fill in the student's details below.")

left, right = st.columns(2)

with left:
    student_type = st.selectbox(
        "🎓 Student Type",
        ["School", "Undergraduate", "Graduate"]
    )

    sleep_hours = st.number_input(
        "😴 Sleep Hours",
        0.0,
        12.0,
        7.0
    )

    study_hours = st.number_input(
        "📚 Study Hours",
        0.0,
        15.0,
        4.0
    )

    social_media = st.number_input(
        "📱 Social Media Hours",
        0.0,
        15.0,
        2.0
    )

with right:
    attendance = st.number_input(
        "🎓 Attendance %",
        0.0,
        100.0,
        80.0
    )

    exam_pressure = st.slider(
        "🔥 Exam Pressure",
        1,
        10,
        5
    )

    family_support = st.slider(
        "❤️ Family Support",
        1,
        10,
        5
    )

st.caption("Click below to analyze stress level")

button_col1, button_col2, button_col3 = st.columns([1, 1.2, 1])
with button_col2:
    predict = st.button("🔍 Predict Stress Level", use_container_width=True, type="primary")

if predict:
    with st.spinner("🧠 AI is analyzing the student's lifestyle..."):
        student_type_map = {
            "School": 0,
            "Undergraduate": 1,
            "Graduate": 2
        }

        student = pd.DataFrame({
            "Student_Type": [student_type_map[student_type]],
            "Sleep_Hours": [sleep_hours],
            "Study_Hours": [study_hours],
            "Social_Media_Hours": [social_media],
            "Attendance": [attendance],
            "Exam_Pressure": [exam_pressure],
            "Family_Support": [family_support]
        })

        student_scaled = scaler.transform(student)
        prediction = model.predict(student_scaled)[0]
        probability = model.predict_proba(student_scaled)[0]

        low_prob = probability[0] * 100
        high_prob = probability[1] * 100

    st.markdown("---")
    st.header("📈 Prediction Result")

    if prediction == 1:
        st.markdown(f"""
<div style="background:#FFECEC;padding:20px;border-radius:16px;border-left:6px solid red;">
<h3 style="margin:0; color:#B91C1C;">🚨 HIGH STRESS</h3>
<p style="margin:6px 0 0 0; color:#475569;">Confidence: {high_prob:.2f}%</p>
<p style="margin:6px 0 0 0; color:#334155;">The student may need extra support and rest.</p>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
<div style="background:#ECFFF3;padding:20px;border-radius:16px;border-left:6px solid green;">
<h3 style="margin:0; color:#166534;">😊 LOW STRESS</h3>
<p style="margin:6px 0 0 0; color:#475569;">Confidence: {low_prob:.2f}%</p>
<p style="margin:6px 0 0 0; color:#334155;">The student appears to have a healthy lifestyle.</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📊 Prediction Confidence")
    confidence_value = max(low_prob, high_prob) / 100
    st.progress(confidence_value)
    st.caption(f"{confidence_value * 100:.2f}% Confidence")

    st.markdown("---")
    st.subheader("📋 Student Summary")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='summary-card'><div class='summary-icon'>😴</div><div class='summary-title'>Sleep</div><div class='summary-value'>{sleep_hours} Hours</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='summary-card'><div class='summary-icon'>📚</div><div class='summary-title'>Study</div><div class='summary-value'>{study_hours} Hours</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='summary-card'><div class='summary-icon'>🎓</div><div class='summary-title'>Attendance</div><div class='summary-value'>{attendance}%</div></div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("💡 Recommendations")

    if prediction == 1:
        st.markdown("""
- Maintain 7–8 hours of sleep
- Reduce excessive study pressure
- Take regular breaks
- Limit social media usage
- Spend quality time with family
""")
    else:
        st.markdown("""
- Maintain 7–8 hours of sleep
- Keep attendance above 80%
- Continue balancing study and recreation
- Maintain family interaction
""")

st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#64748b; font-size:0.95rem; padding-top:0.2rem;'>
<hr style='border:0; border-top:1px solid #e2e8f0; margin-bottom:0.8rem;'>
Developed by<br>
Nikhil Kushwah<br>
B.Tech CSE (AI)
</div>
""", unsafe_allow_html=True)

st.caption("Note: This prediction is for educational purposes only.")
