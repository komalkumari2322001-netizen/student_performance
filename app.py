"""
app.py
Streamlit app — Student Performance Predictor
"""
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Student Performance Predictor",
                   page_icon="🎓", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("student_model.pkl")

model = load_model()

st.title("🎓 Student Performance Predictor")
st.markdown("Fill in the student details below to predict their **final score**.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.slider("Study Hours / day", 0.0, 10.0, 5.0, 0.5)
        attendance = st.slider("Attendance (%)", 40.0, 100.0, 85.0, 1.0)
        previous_score = st.slider("Previous Exam Score", 30.0, 100.0, 70.0, 1.0)
        sleep_hours = st.slider("Sleep Hours / day", 4.0, 10.0, 7.0, 0.5)

    with col2:
        extracurricular = st.selectbox("Extracurricular Activities", [0, 1, 2],
                                       format_func=lambda x: {0: "None", 1: "1 Activity", 2: "2+ Activities"}[x])
        parent_education = st.selectbox("Parent Education Level", [0, 1, 2, 3],
                                        format_func=lambda x: {0: "None", 1: "High School",
                                                               2: "Undergraduate", 3: "Postgraduate"}[x])
        internet_access = st.selectbox("Internet Access at Home", [0, 1],
                                       format_func=lambda x: {0: "No", 1: "Yes"}[x])

    submitted = st.form_submit_button("🔮 Predict Score")

if submitted:
    input_df = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
        "extracurricular": extracurricular,
        "parent_education": parent_education,
        "internet_access": internet_access,
    }])

    pred = model.predict(input_df)[0]
    pred = float(np.clip(pred, 0, 100))

    # Grade
    if pred >= 90:    grade, emoji, color = "A+", "🌟", "#2ecc71"
    elif pred >= 80:  grade, emoji, color = "A",  "✅", "#27ae60"
    elif pred >= 70:  grade, emoji, color = "B",  "👍", "#f39c12"
    elif pred >= 60:  grade, emoji, color = "C",  "📘", "#e67e22"
    elif pred >= 50:  grade, emoji, color = "D",  "⚠️", "#e74c3c"
    else:             grade, emoji, color = "F",  "❌", "#c0392b"

    st.markdown("---")
    st.markdown(
        f"""
        <div style="background-color:{color};padding:25px;border-radius:12px;
                    text-align:center;color:white;">
            <h2 style="margin:0;">Predicted Final Score</h2>
            <h1 style="margin:8px 0;font-size:56px;">{pred:.1f}</h1>
            <h3 style="margin:0;">{emoji} Grade: {grade}</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### 📈 Prediction Insights")
    c1, c2, c3 = st.columns(3)
    c1.metric("Score", f"{pred:.1f}/100")
    c2.metric("Grade", grade)
    c3.metric("Status", "Pass ✅" if pred >= 50 else "Fail ❌")

    with st.expander("📋 Input Summary"):
        st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)

st.markdown("---")
st.caption("Built with ❤️ using Streamlit + Scikit-learn | RandomForestRegressor")