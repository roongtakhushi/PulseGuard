import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# Page Config & Reference White + Blue Clinical Theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PulseGuard | Heart Disease Prediction Intelligence",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F172A;
}

.stApp, [data-testid="stAppViewContainer"] {
    background-color: #F5F9FF;
    color: #0F172A;
}

.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 1.25rem !important;
    max-width: 1320px;
}

section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div:first-child {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
    color: #0F172A;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

section[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    text-align: left;
    justify-content: flex-start;
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
    font-weight: 500;
    border: 1px solid transparent;
    background-color: transparent;
    color: #334155;
    transition: all 0.15s ease;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
    background-color: #EFF6FF;
    color: #2563EB;
}
section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}

.pg-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.9rem;
}

.pg-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
    border: 1px solid #DBEAFE;
    border-radius: 12px;
    padding: 1.2rem 1.45rem;
    margin-bottom: 1rem;
}

.pg-kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    color: #64748B;
}

.pg-kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
}

.pg-badge-ready {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #DCFCE7;
    color: #16A34A;
    border: 1px solid #BBF7D0;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
}

.pg-badge-ver {
    display: inline-flex;
    align-items: center;
    background: #F1F5F9;
    color: #475569;
    border: 1px solid #E2E8F0;
    padding: 0.25rem 0.6rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
}

.pg-badge-best {
    display: inline-flex;
    align-items: center;
    background: #DCFCE7;
    color: #16A34A;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
}

div.stButton > button[kind="primary"] {
    background-color: #2563EB;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    color: #FFFFFF;
}
div.stButton > button[kind="primary"]:hover {
    background-color: #1D4ED8;
}

/* Force light-mode styling on all bordered containers, labels, and inputs */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
}

label, .stNumberInput label, .stSelectbox label, [data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    font-weight: 500 !important;
}

div.stButton > button[kind="secondary"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px;
    font-weight: 500;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: #EFF6FF !important;
    border-color: #2563EB !important;
    color: #2563EB !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Load Verified Experiment Artifacts & Original Dataset
# -----------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    return pd.read_csv("heart.csv")


@st.cache_resource
def load_experiment_artifacts():
    with open("experiment_results.json", "r") as f:
        results_data = json.load(f)
    bundle = joblib.load("best_model.joblib")
    return results_data, bundle


try:
    df = load_dataset()
    exp_data, model_bundle = load_experiment_artifacts()
    exp_a = exp_data["experiment_a_original"]
    exp_b = exp_data["experiment_b_augmented"]
    winning_exp_label = exp_data["winning_approach"]
    winning_model_name = exp_data["winning_model"]
    aug_helped = exp_data["augmentation_helped"]
    winning_metrics = (exp_b if aug_helped else exp_a)[winning_model_name]
    feature_names = model_bundle["feature_names"]
    system_ready = True
except Exception as exc:
    system_ready = False
    load_error = str(exc)

# -----------------------------------------------------------------------------
# Session State
# -----------------------------------------------------------------------------
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Overview"

DEFAULT_INPUTS = {
    "age": 50, "sex": 1, "cp": 0, "trestbps": 120, "chol": 200,
    "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
    "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2,
}
for k, v in DEFAULT_INPUTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -----------------------------------------------------------------------------
# Left Sidebar Panel
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 0.75rem 0 1rem 0;">
            <div style="background:#DBEAFE; color:#2563EB; width:52px; height:52px; border-radius:14px;
                        display:inline-flex; align-items:center; justify-content:center; font-size:1.65rem;
                        margin-bottom:0.5rem;">🫀</div>
            <div style="font-size:1.25rem; font-weight:700; color:#0F172A;">PulseGuard</div>
            <div style="font-size:0.75rem; color:#64748B; line-height:1.3;">Heart Disease Prediction<br/>Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("Overview", "⊞  Overview"),
        ("Patient Diagnosis", "🩺  Patient Diagnosis"),
        ("Model Analytics", "📊  Model Analytics"),
    ]
    for tab_key, tab_label in nav_items:
        btn_type = "primary" if st.session_state.active_tab == tab_key else "secondary"
        if st.button(tab_label, key=f"nav_{tab_key}", type=btn_type, use_container_width=True):
            st.session_state.active_tab = tab_key
            st.rerun()

    st.divider()
    st.markdown(
        """
        <div style="font-size:0.75rem; color:#64748B; line-height:1.4;">
            <div style="color:#2563EB; font-weight:600; margin-bottom:2px;">〰️ AI-Powered</div>
            Cardiovascular Risk Assessment<br/>
            <span style="font-size:0.7rem;">Target: 0 = Healthy, 1 = Disease</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str = ""):
    status_badge = (
        '<span class="pg-badge-ready">● MODEL READY</span>'
        if system_ready
        else '<span style="color:#DC2626; font-family:JetBrains Mono; font-weight:600;">● ERROR</span>'
    )
    sub_html = f'<div style="font-size:0.85rem; color:#64748B; margin-top:2px;">{subtitle}</div>' if subtitle else ""
    html = (
        '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;">'
        f'<div><div style="font-size:1.45rem; font-weight:700; color:#0F172A;">{title}</div>{sub_html}</div>'
        f'<div style="display:flex; gap:8px; align-items:center;">{status_badge}<span class="pg-badge-ver">v1.0.4</span></div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


if not system_ready:
    render_page_header("System Error")
    st.error(f"Missing experiment artifacts. Run `python ml_experiments.py` first. Details: {load_error}")
    st.stop()

# =============================================================================
# TAB 1 — OVERVIEW
# =============================================================================
if st.session_state.active_tab == "Overview":
    render_page_header("Overview")

    st.markdown(
        """
        <div class="pg-hero">
            <div style="font-size:1.35rem; font-weight:700; color:#0F172A;">Cardiovascular Intelligence Overview</div>
            <div style="font-size:0.88rem; color:#475569; margin-top:4px;">
                Machine learning system evaluated with Nested 5-Fold Stratified Cross-Validation on clinical records (<code>heart.csv</code>) across 5 ML algorithms.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    neg_count = exp_data["class_distribution"]["no_disease"]
    pos_count = exp_data["class_distribution"]["heart_disease"]
    active_exp = exp_b if aug_helped else exp_a
    best_cv_acc = max(m["accuracy_mean"] for m in active_exp.values())
    best_roc_auc = max(m["roc_auc_mean"] for m in active_exp.values())

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"""<div class="pg-card">
                <div class="pg-kpi-value">{len(df)}</div>
                <div class="pg-kpi-label">Original Records</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="pg-card">
                <div class="pg-kpi-value" style="color:#2563EB;">{best_cv_acc*100:.1f}%</div>
                <div class="pg-kpi-label">Best CV Accuracy</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="pg-card">
                <div class="pg-kpi-value" style="color:#2563EB;">{best_roc_auc:.3f}</div>
                <div class="pg-kpi-label">Best ROC-AUC</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""<div class="pg-card">
                <div class="pg-kpi-value">{len(active_exp)}</div>
                <div class="pg-kpi-label">Models Evaluated</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            f"""<div class="pg-card">
                <div class="pg-kpi-value">{neg_count} / {pos_count}</div>
                <div class="pg-kpi-label">No Disease / Disease</div>
            </div>""",
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown("**Heart Disease Class Distribution (`heart.csv`)**")
            dist_df = pd.DataFrame({
                "Class": [
                    f"No Disease [0] ({neg_count/len(df)*100:.1f}%)",
                    f"Heart Disease [1] ({pos_count/len(df)*100:.1f}%)",
                ],
                "Count": [neg_count, pos_count],
            })
            fig_dist = px.pie(
                dist_df, names="Class", values="Count", hole=0.62,
                color="Class",
                color_discrete_map={
                    dist_df["Class"].iloc[0]: "#93C5FD",
                    dist_df["Class"].iloc[1]: "#2563EB",
                },
            )
            fig_dist.add_annotation(
                text=f"<b>{len(df)}</b><br><span style='font-size:11px;color:#64748B'>Patients</span>",
                x=0.5, y=0.5, showarrow=False, font=dict(size=18, color="#0F172A"),
            )
            fig_dist.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=250, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_dist, use_container_width=True)

    with c_right:
        with st.container(border=True):
            st.markdown(f"**Model CV Accuracy — {winning_exp_label}**")
            comp_df = pd.DataFrame([
                {
                    "Short": res["short"],
                    "Model": name,
                    "Accuracy (%)": res["accuracy_mean"] * 100,
                    "Color": "#2563EB" if name == winning_model_name else "#93C5FD",
                }
                for name, res in active_exp.items()
            ])
            fig_comp = go.Figure(go.Bar(
                x=comp_df["Short"],
                y=comp_df["Accuracy (%)"],
                marker_color=comp_df["Color"],
                text=[f"{v:.1f}%" for v in comp_df["Accuracy (%)"]],
                textposition="outside",
                hovertext=comp_df["Model"],
            ))
            fig_comp.update_layout(
                margin=dict(t=20, b=10, l=10, r=10),
                height=250,
                yaxis_range=[0, 110],
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_comp, use_container_width=True)

    b_left, b_right = st.columns([3, 1])
    with b_left:
        st.markdown(
            f"""
            <div class="pg-card">
                <div style="display:flex; align-items:center; gap:10px; margin-bottom:0.65rem;">
                    <span style="font-weight:700; font-size:0.95rem;">🏆 Selected Best Model: {winning_model_name}</span>
                    <span class="pg-badge-best">{winning_exp_label}</span>
                </div>
                <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap:1rem;">
                    <div><div class="pg-kpi-label">Accuracy</div><div style="font-size:1.05rem; font-weight:700;">{winning_metrics['accuracy_mean']*100:.1f}% ± {winning_metrics['accuracy_std']*100:.1f}%</div></div>
                    <div><div class="pg-kpi-label">Recall</div><div style="font-size:1.05rem; font-weight:700;">{winning_metrics['recall_mean']*100:.1f}%</div></div>
                    <div><div class="pg-kpi-label">Precision</div><div style="font-size:1.05rem; font-weight:700;">{winning_metrics['precision_mean']*100:.1f}%</div></div>
                    <div><div class="pg-kpi-label">F1-Score</div><div style="font-size:1.05rem; font-weight:700;">{winning_metrics['f1_mean']*100:.1f}%</div></div>
                    <div><div class="pg-kpi-label">ROC-AUC</div><div style="font-size:1.05rem; font-weight:700;">{winning_metrics['roc_auc_mean']:.3f}</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b_right:
        if st.button("START NEW DIAGNOSIS →", type="primary", use_container_width=True):
            st.session_state.active_tab = "Patient Diagnosis"
            st.rerun()

# =============================================================================
# TAB 2 — PATIENT DIAGNOSIS
# =============================================================================
elif st.session_state.active_tab == "Patient Diagnosis":
    render_page_header(
        "Patient Diagnosis",
        "Enter the patient's clinical parameters to predict heart disease risk (0 = No Disease, 1 = Heart Disease).",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.markdown("**👤 Patient Information**")
            p1, p2 = st.columns(2)
            with p1:
                age = st.number_input("Age (years)", min_value=18, max_value=100, value=int(st.session_state.age))
            with p2:
                sex = st.selectbox(
                    "Sex", [1, 0],
                    index=0 if st.session_state.sex == 1 else 1,
                    format_func=lambda x: "Male" if x == 1 else "Female",
                )

        with st.container(border=True):
            st.markdown("**🫀 Cardiac Indicators**")
            cp = st.selectbox(
                "Chest Pain Type", [0, 1, 2, 3],
                index=[0, 1, 2, 3].index(int(st.session_state.cp)),
                format_func=lambda x: {
                    0: "Typical Angina (TA)",
                    1: "Atypical Angina (ATA)",
                    2: "Non-Anginal Pain (NAP)",
                    3: "Asymptomatic (ASY)",
                }[x],
            )
            restecg = st.selectbox(
                "Resting ECG", [0, 1, 2],
                index=[0, 1, 2].index(int(st.session_state.restecg)),
                format_func=lambda x: {0: "Normal", 1: "ST-T Wave Abnormality", 2: "LV Hypertrophy"}[x],
            )
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL", [0, 1],
                index=[0, 1].index(int(st.session_state.fbs)),
                format_func=lambda x: "Normal (<= 120 mg/dL)" if x == 0 else "Elevated (> 120 mg/dL)",
            )
            c_extra1, c_extra2 = st.columns(2)
            with c_extra1:
                ca = st.selectbox("Major Vessels (ca)", [0, 1, 2, 3, 4], index=int(st.session_state.ca))
            with c_extra2:
                thal = st.selectbox(
                    "Thalassemia (thal)", [1, 2, 3],
                    index=[1, 2, 3].index(int(st.session_state.thal)) if int(st.session_state.thal) in [1, 2, 3] else 1,
                    format_func=lambda x: {1: "Normal", 2: "Fixed Defect", 3: "Reversible Defect"}[x],
                )

    with col_b:
        with st.container(border=True):
            st.markdown("**📈 Clinical Measurements**")
            m1, m2 = st.columns(2)
            with m1:
                trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=220, value=int(st.session_state.trestbps))
            with m2:
                chol = st.number_input("Cholesterol (mg/dL)", min_value=100, max_value=600, value=int(st.session_state.chol))

        with st.container(border=True):
            st.markdown("**🏃 Exercise / ECG Indicators**")
            e1, e2 = st.columns(2)
            with e1:
                thalach = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=int(st.session_state.thalach))
                oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=6.5, value=float(st.session_state.oldpeak), step=0.1)
            with e2:
                exang = st.selectbox(
                    "Exercise Induced Angina", [0, 1],
                    index=[0, 1].index(int(st.session_state.exang)),
                    format_func=lambda x: "No" if x == 0 else "Yes",
                )
                slope = st.selectbox(
                    "ST Slope", [0, 1, 2],
                    index=[0, 1, 2].index(int(st.session_state.slope)),
                    format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x],
                )

    # Model selection & action bar
    model_source_dict = model_bundle["augmented_models"] if aug_helped else model_bundle["original_models"]
    model_names = list(model_source_dict.keys())
    default_idx = model_names.index(winning_model_name) if winning_model_name in model_names else 0

    act1, act2, act3, act4, act5 = st.columns([1.8, 1, 1, 0.8, 1.8])
    with act1:
        selected_model_name = st.selectbox(
            "Model", model_names, index=default_idx, label_visibility="collapsed"
        )
    with act2:
        if st.button("Low-Risk Demo", use_container_width=True):
            st.session_state.update({
                "age": 41, "sex": 0, "cp": 1, "trestbps": 120, "chol": 195,
                "fbs": 0, "restecg": 1, "thalach": 175, "exang": 0,
                "oldpeak": 0.2, "slope": 2, "ca": 0, "thal": 2,
            })
            st.rerun()
    with act3:
        if st.button("High-Risk Demo", use_container_width=True):
            st.session_state.update({
                "age": 63, "sex": 1, "cp": 3, "trestbps": 150, "chol": 285,
                "fbs": 1, "restecg": 0, "thalach": 115, "exang": 1,
                "oldpeak": 2.8, "slope": 1, "ca": 2, "thal": 3,
            })
            st.rerun()
    with act4:
        if st.button("↺ Reset", use_container_width=True):
            st.session_state.update(DEFAULT_INPUTS)
            st.rerun()
    with act5:
        run_pred = st.button("▶ RUN HEART DISEASE PREDICTION", type="primary", use_container_width=True)

    if run_pred:
        with st.spinner("Running prediction..."):
            input_df = pd.DataFrame([{
                "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
                "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
                "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
            }])[feature_names]
            model = model_source_dict[selected_model_name]
            pred = int(model.predict(input_df)[0])
            prob = float(model.predict_proba(input_df)[0][1]) if hasattr(model, "predict_proba") else None

        risk_color = "#DC2626" if pred == 1 else "#16A34A"
        bg_alert = "#FEF2F2" if pred == 1 else "#F0FDF4"
        border_alert = "#FECACA" if pred == 1 else "#BBF7D0"
        alert_title = "High Risk Detected" if pred == 1 else "Low Risk Detected"
        alert_sub = (
            "The model predicts a higher likelihood of heart disease (class 1)."
            if pred == 1
            else "The model predicts a lower likelihood of heart disease (class 0)."
        )
        pred_text = "Heart Disease (1)" if pred == 1 else "No Heart Disease (0)"
        risk_lvl = "High Risk" if pred == 1 else "Low Risk"

        res_left, res_right = st.columns([1.4, 1])
        with res_left:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="background:{bg_alert}; border:1px solid {border_alert}; border-radius:10px; padding:0.75rem 1rem; margin-bottom:0.75rem;">
                        <div style="color:{risk_color}; font-weight:700; font-size:1rem;">♥ {alert_title}</div>
                        <div style="color:#475569; font-size:0.82rem;">{alert_sub}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                g_col, info_col = st.columns([1, 1])
                with g_col:
                    if prob is not None:
                        fig_ring = go.Figure(go.Pie(
                            values=[prob * 100, (1 - prob) * 100],
                            hole=0.72,
                            marker_colors=[risk_color, "#E2E8F0"],
                            textinfo="none",
                            hoverinfo="none",
                            sort=False,
                        ))
                        fig_ring.add_annotation(
                            text=f"<b>{prob*100:.0f}%</b><br><span style='font-size:11px;color:#64748B'>Risk Score</span>",
                            x=0.5, y=0.5, showarrow=False, font=dict(size=22, color="#0F172A"),
                        )
                        fig_ring.update_layout(showlegend=False, height=210, margin=dict(t=5, b=5, l=5, r=5))
                        st.plotly_chart(fig_ring, use_container_width=True)
                with info_col:
                    conf_line = f'<div><span style="color:#64748B;">Probability:</span> <strong>{prob*100:.1f}%</strong></div>' if prob is not None else ""
                    st.markdown(
                        f"""
                        <div style="padding-top:0.5rem; font-size:0.88rem; line-height:1.9;">
                            <div><span style="color:#64748B;">Prediction:</span> <strong style="color:{risk_color};">{pred_text}</strong></div>
                            <div><span style="color:#64748B;">Risk Level:</span> <strong style="color:{risk_color};">{risk_lvl}</strong></div>
                            {conf_line}
                            <div><span style="color:#64748B;">Model Used:</span> <strong>{selected_model_name}</strong></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with res_right:
            with st.container(border=True):
                st.markdown("**📋 Input Summary**")
                summary_df = pd.DataFrame([
                    ("Age", f"{age} yrs"),
                    ("Sex", "Male" if sex == 1 else "Female"),
                    ("Chest Pain Type", ["TA", "ATA", "NAP", "ASY"][cp]),
                    ("Resting BP", f"{trestbps} mm Hg"),
                    ("Cholesterol", f"{chol} mg/dL"),
                    ("Max Heart Rate", f"{thalach} bpm"),
                    ("Exercise Angina", "Yes" if exang == 1 else "No"),
                    ("ST Depression", f"{oldpeak}"),
                    ("ST Slope", ["Upsloping", "Flat", "Downsloping"][slope]),
                ], columns=["Parameter", "Value"])
                st.dataframe(summary_df, use_container_width=True, hide_index=True, height=265)

        st.info(
            "ⓘ **Disclaimer:** This tool is for educational and research purposes only and is not a "
            "substitute for professional medical evaluation."
        )

# =============================================================================
# TAB 3 — MODEL ANALYTICS
# =============================================================================
elif st.session_state.active_tab == "Model Analytics":
    render_page_header(
        "Model Analytics",
        "Evaluate model performance, compare the 5 algorithms, and inspect cross-validation insights.",
    )

    active_dict = exp_b if aug_helped else exp_a
    active_models = model_bundle["augmented_models"] if aug_helped else model_bundle["original_models"]

    analytics_model = st.selectbox(
        "Select Model for Detailed Inspection",
        list(active_dict.keys()),
        index=list(active_dict.keys()).index(winning_model_name),
    )
    res = active_dict[analytics_model]

    # Top 6 KPI cards with mean ± std
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    for col, (lbl, val, std_val, is_pct) in zip(
        [m1, m2, m3, m4, m5, m6],
        [
            ("Accuracy", res["accuracy_mean"], res["accuracy_std"], True),
            ("Recall", res["recall_mean"], res["recall_std"], True),
            ("Precision", res["precision_mean"], res["precision_std"], True),
            ("F1-Score", res["f1_mean"], res["f1_std"], True),
            ("ROC-AUC", res["roc_auc_mean"], res["roc_auc_std"], False),
            ("OOF Specificity", res["oof_specificity"], None, True),
        ],
    ):
        disp = f"{val*100:.1f}%" if is_pct else f"{val:.3f}"
        sub = f"± {std_val*100:.1f}%" if (std_val is not None and is_pct) else (f"± {std_val:.3f}" if std_val is not None else "303 OOF")
        with col:
            st.markdown(
                f"""<div class="pg-card">
                    <div class="pg-kpi-value">{disp}</div>
                    <div class="pg-kpi-label">{lbl} <span style="color:#94A3B8;">({sub})</span></div>
                </div>""",
                unsafe_allow_html=True,
            )

    # Row 1: Accuracy & ROC-AUC Comparison across the 5 models
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Model Accuracy Comparison (%)**")
            acc_df = pd.DataFrame([
                {
                    "Model": r["short"],
                    "Full": m_name,
                    "Accuracy (%)": r["accuracy_mean"] * 100,
                    "Color": "#2563EB" if m_name == analytics_model else "#93C5FD",
                }
                for m_name, r in active_dict.items()
            ])
            fig_acc = go.Figure(go.Bar(
                x=acc_df["Model"], y=acc_df["Accuracy (%)"],
                marker_color=acc_df["Color"],
                text=[f"{v:.1f}%" for v in acc_df["Accuracy (%)"]],
                textposition="outside", hovertext=acc_df["Full"],
            ))
            fig_acc.update_layout(height=260, margin=dict(t=20, b=10, l=10, r=10), yaxis_range=[60, 105], plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_acc, use_container_width=True)

    with c2:
        with st.container(border=True):
            st.markdown("**Model ROC-AUC Comparison**")
            auc_df = pd.DataFrame([
                {
                    "Model": r["short"],
                    "Full": m_name,
                    "ROC-AUC": r["roc_auc_mean"],
                    "Color": "#2563EB" if m_name == analytics_model else "#93C5FD",
                }
                for m_name, r in active_dict.items()
            ])
            fig_auc = go.Figure(go.Bar(
                x=auc_df["Model"], y=auc_df["ROC-AUC"],
                marker_color=auc_df["Color"],
                text=[f"{v:.3f}" for v in auc_df["ROC-AUC"]],
                textposition="outside", hovertext=auc_df["Full"],
            ))
            fig_auc.update_layout(height=260, margin=dict(t=20, b=10, l=10, r=10), yaxis_range=[0.6, 1.05], plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_auc, use_container_width=True)

    # Row 2: Recall & F1 Comparison + Confusion Matrix
    r2_l, r2_r = st.columns(2)
    with r2_l:
        with st.container(border=True):
            st.markdown("**Recall & F1-Score Comparison (%)**")
            rf_rows = []
            for m_name, r in active_dict.items():
                rf_rows.append({"Model": r["short"], "Metric": "Recall", "Score (%)": r["recall_mean"] * 100})
                rf_rows.append({"Model": r["short"], "Metric": "F1-Score", "Score (%)": r["f1_mean"] * 100})
            fig_rf = px.bar(
                pd.DataFrame(rf_rows), x="Model", y="Score (%)", color="Metric", barmode="group",
                color_discrete_map={"Recall": "#2563EB", "F1-Score": "#60A5FA"},
                text_auto=".1f",
            )
            fig_rf.update_layout(height=260, margin=dict(t=15, b=10, l=10, r=10), yaxis_range=[55, 100], plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rf, use_container_width=True)

    with r2_r:
        with st.container(border=True):
            st.markdown(f"**Out-of-Fold Confusion Matrix — {analytics_model}**")
            cm = np.array(res["oof_cm"])
            z_text = [
                [f"TN: {cm[0,0]}", f"FP: {cm[0,1]}"],
                [f"FN: {cm[1,0]}", f"TP: {cm[1,1]}"],
            ]
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=["No Disease (0)", "Heart Disease (1)"],
                y=["No Disease (0)", "Heart Disease (1)"],
                text=z_text,
                texttemplate="%{text}",
                colorscale=[[0, "#EFF6FF"], [1, "#1D4ED8"]],
                showscale=False,
            ))
            fig_cm.update_layout(
                height=260,
                margin=dict(t=10, b=30, l=30, r=10),
                xaxis_title="Predicted",
                yaxis_title="Actual",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    # Row 3: Feature Importance + Methodology & Info
    r3_l, r3_r = st.columns(2)
    with r3_l:
        with st.container(border=True):
            st.markdown(f"**Feature Importance — {analytics_model}**")
            pipe_model = active_models[analytics_model]
            clf = pipe_model.named_steps["clf"] if hasattr(pipe_model, "named_steps") else pipe_model
            if hasattr(clf, "feature_importances_"):
                fi_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": clf.feature_importances_,
                }).sort_values("Importance", ascending=True).tail(8)
                fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h", text_auto=".3f", color_discrete_sequence=["#2563EB"])
                fig_fi.update_layout(height=250, margin=dict(t=10, b=10, l=10, r=10), plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_fi, use_container_width=True)
            elif hasattr(clf, "coef_"):
                fi_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Importance": np.abs(clf.coef_[0]),
                }).sort_values("Importance", ascending=True).tail(8)
                fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h", text_auto=".3f", color_discrete_sequence=["#2563EB"])
                fig_fi.update_layout(height=250, margin=dict(t=10, b=10, l=10, r=10), plot_bgcolor="#FFFFFF", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_fi, use_container_width=True)
            else:
                st.info(f"`{analytics_model}` does not natively expose feature importance scores.")

    with r3_r:
        with st.container(border=True):
            st.markdown("**Evaluation Methodology & Model Info**")
            info_df = pd.DataFrame([
                ("Selected Model", analytics_model),
                ("Selected Pipeline", winning_exp_label),
                ("Evaluation", "Nested 5-Fold Stratified CV + 3-Fold Tuning"),
                ("Validation Data", "Original real patients only (zero leakage)"),
                ("Target Mapping", "0 = No heart disease, 1 = Heart disease"),
                ("Best Params", str(res["best_params"])),
            ], columns=["Property", "Value"])
            st.dataframe(info_df, use_container_width=True, hide_index=True, height=250)

    # 5-Model Leaderboard
    with st.container(border=True):
        st.markdown("**Model Comparison Leaderboard (Mean ± CV Std)**")
        lb_rows = []
        for m_name, r in active_dict.items():
            lb_rows.append({
                "Model": m_name,
                "Accuracy": f"{r['accuracy_mean']*100:.2f}% ± {r['accuracy_std']*100:.2f}%",
                "Recall": f"{r['recall_mean']*100:.2f}% ± {r['recall_std']*100:.2f}%",
                "Precision": f"{r['precision_mean']*100:.2f}% ± {r['precision_std']*100:.2f}%",
                "F1-Score": f"{r['f1_mean']*100:.2f}% ± {r['f1_std']*100:.2f}%",
                "ROC-AUC": f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f}",
                "OOF Specificity": f"{r['oof_specificity']*100:.2f}%",
            })
        st.dataframe(pd.DataFrame(lb_rows), use_container_width=True, hide_index=True)
