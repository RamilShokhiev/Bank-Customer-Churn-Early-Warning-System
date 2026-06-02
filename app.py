from pathlib import Path
import pickle

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODELS_DIR = BASE_DIR / "saved_models"

FEATURE_COLUMNS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

MODEL_PRIORITY = [
    "gradient_boosting_+_smote.pkl",
    "random_forest_+_smote_tuned.pkl",
    "random_forest_+_smote.pkl",
    "gradient_boosting.pkl",
    "random_forest.pkl",
    "logistic_regression.pkl",
    "decision_tree.pkl",
]

MODEL_COMPARISON = pd.DataFrame(
    [
        ["Logistic Regression", 0.775, 0.284, 0.187],
        ["Decision Tree", 0.681, 0.489, 0.511],
        ["Random Forest", 0.852, 0.579, 0.459],
        ["Gradient Boosting", 0.871, 0.605, 0.489],
        ["Gradient Boosting + SMOTE", 0.866, 0.628, 0.651],
        ["Random Forest + SMOTE", 0.850, 0.602, 0.570],
    ],
    columns=["Model", "ROC-AUC", "F1", "Recall"],
)

FALLBACK_DRIVERS = pd.DataFrame(
    [
        ["Age", 0.24],
        ["Number of Products", 0.20],
        ["Balance", 0.17],
        ["Is Active Member", 0.13],
        ["Credit Score", 0.10],
        ["Geography Segment", 0.09],
    ],
    columns=["Driver", "Importance"],
)

PALETTE = ["#005f73", "#7b2cbf", "#bb3e03", "#2d6a4f", "#ae2012", "#334155", "#9b2226"]


st.set_page_config(page_title="AI Retention Platform", layout="wide")

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: Inter, "Segoe UI", Roboto, Arial, sans-serif;
        letter-spacing: 0;
    }
    header[data-testid="stHeader"] {
        background: #0b0f17 !important;
        box-shadow: none;
        color: #f8fafc !important;
        height: 3.5rem;
        visibility: visible !important;
    }
    header[data-testid="stHeader"] *,
    [data-testid="stToolbar"] *,
    [data-testid="stStatusWidget"] * {
        color: #f8fafc !important;
        opacity: 1 !important;
    }
    header[data-testid="stHeader"] svg,
    [data-testid="stToolbar"] svg,
    [data-testid="stStatusWidget"] svg {
        color: #f8fafc !important;
        fill: none !important;
        stroke: currentColor !important;
    }
    header[data-testid="stHeader"] svg path,
    header[data-testid="stHeader"] svg circle,
    [data-testid="stToolbar"] svg path,
    [data-testid="stToolbar"] svg circle,
    [data-testid="stStatusWidget"] svg path,
    [data-testid="stStatusWidget"] svg circle {
        fill: currentColor !important;
        stroke: currentColor !important;
    }
    header[data-testid="stHeader"] svg rect,
    [data-testid="stToolbar"] svg rect,
    [data-testid="stStatusWidget"] svg rect {
        fill: transparent !important;
        stroke: transparent !important;
    }
    [data-testid="stToolbar"],
    [data-testid="stStatusWidget"] {
        display: flex !important;
        height: auto !important;
        visibility: visible !important;
        opacity: 1 !important;
    }
    #MainMenu {
        display: flex !important;
        height: auto !important;
        opacity: 1 !important;
        visibility: visible !important;
    }
    #MainMenu button,
    #MainMenu [role="button"],
    button[aria-label="Main menu"],
    button[aria-label="Menu"],
    button[title="Main menu"],
    button[title="Menu"] {
        align-items: center !important;
        background: transparent !important;
        border: 0 !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        color: #f8fafc !important;
        display: flex !important;
        height: 32px !important;
        justify-content: center !important;
        opacity: 1 !important;
        padding: 0 8px !important;
        position: relative !important;
        visibility: visible !important;
        width: 32px !important;
    }
    #MainMenu button:hover,
    #MainMenu [role="button"]:hover,
    button[aria-label="Main menu"]:hover,
    button[aria-label="Menu"]:hover,
    button[title="Main menu"]:hover,
    button[title="Menu"]:hover {
        background: #182233 !important;
    }
    #MainMenu svg,
    #MainMenu img,
    button[aria-label="Main menu"] svg,
    button[aria-label="Menu"] svg,
    button[title="Main menu"] svg,
    button[title="Menu"] svg {
        opacity: 0 !important;
        pointer-events: none !important;
    }
    #MainMenu button::before,
    #MainMenu [role="button"]::before,
    button[aria-label="Main menu"]::before,
    button[aria-label="Menu"]::before,
    button[title="Main menu"]::before,
    button[title="Menu"]::before {
        color: #f8fafc !important;
        content: "\\22EE";
        font-size: 23px;
        font-weight: 850;
        left: 50%;
        line-height: 1;
        pointer-events: none;
        position: absolute;
        top: 50%;
        transform: translate(-50%, -50%);
    }
    [data-testid="stDecoration"] { display: none !important; }
    .stDeployButton,
    [data-testid="stDeployButton"] {
        display: block !important;
        visibility: visible !important;
    }
    .stApp { background: #eef2f6; color: #0f172a; }
    .main .block-container { color: #0f172a; }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #182433;
    }
    h1, h2, h3, h4 {
        color: #0b1220 !important;
        font-weight: 850;
    }
    [data-testid="stSidebar"] { background: #0b1220; }
    [data-testid="stSidebar"] * { color: #f8fafc; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label span,
    [data-testid="stSidebar"] label p {
        color: #e5edf6 !important;
        font-weight: 750;
    }
    [data-testid="stSidebar"] .stRadio label {
        border-radius: 8px;
        padding: 6px 8px;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label,
    [data-testid="stSidebar"] div[role="radiogroup"] label *,
    [data-testid="stSidebar"] div[role="radio"],
    [data-testid="stSidebar"] div[role="radio"] * {
        color: #e5edf6 !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: #172235;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color: #cbd5e1 !important;
        font-weight: 800;
    }
    [data-testid="stSidebar"] code {
        background: #f8fafc !important;
        color: #0b1220 !important;
        border: 1px solid #cbd5e1;
        font-weight: 750;
    }
    .model-file {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        color: #0b1220;
        font-family: "Cascadia Mono", Consolas, monospace;
        font-size: .82rem;
        font-weight: 800;
        line-height: 1.45;
        margin-top: 8px;
        overflow-wrap: anywhere;
        padding: 10px 12px;
        white-space: normal;
    }
    .brand {
        border-bottom: 1px solid rgba(255,255,255,.16);
        margin-bottom: 1rem;
        padding-bottom: 1rem;
    }
    .brand-title { color: #fff; font-size: 1.25rem; font-weight: 850; }
    .brand-subtitle { color: #d7dee8; font-size: .88rem; margin-top: .25rem; }
    .kicker {
        color: #005f73;
        font-size: .78rem;
        font-weight: 850;
        letter-spacing: 0;
        text-transform: uppercase;
    }
    .hero-title {
        color: #0b1220;
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 900;
        line-height: 1.05;
        margin: .2rem 0 .4rem;
    }
    .hero-subtitle { color: #1e293b; font-size: 1.18rem; font-weight: 750; }
    .body-copy { color: #334155 !important; font-size: 1rem; line-height: 1.65; max-width: 860px; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        box-shadow: 0 12px 28px rgba(15,23,42,.08);
        padding: 16px 18px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #334155 !important;
        font-weight: 800;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #020617 !important;
        font-weight: 900;
    }
    div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        box-shadow: 0 12px 28px rgba(15,23,42,.07);
    }
    .mini-card, .strategy-card, .action-card, .risk-result {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        box-shadow: 0 12px 28px rgba(15,23,42,.07);
        padding: 16px;
    }
    .mini-card strong, .strategy-card strong, .action-card strong {
        color: #0b1220;
        display: block;
        margin-bottom: 6px;
    }
    .mini-card span, .strategy-card span, .action-card span { color: #334155; line-height: 1.5; }
    .strategy-card { border-top: 5px solid #005f73; min-height: 126px; }
    .risk-result { margin: 12px 0 18px; padding: 22px; }
    .risk-low { border-left: 7px solid #2d6a4f; }
    .risk-medium { border-left: 7px solid #bb3e03; }
    .risk-high { border-left: 7px solid #ae2012; }
    .risk-label { color: #334155; font-size: .78rem; font-weight: 850; text-transform: uppercase; }
    .risk-value { color: #020617; font-size: 2.6rem; font-weight: 900; line-height: 1; margin-top: 8px; }
    .badge {
        border-radius: 8px;
        display: inline-block;
        font-weight: 850;
        margin-top: 12px;
        padding: 8px 12px;
    }
    .badge-low { background: #dff4e8; color: #14532d; border: 1px solid #8fd0a8; }
    .badge-medium { background: #fff0cc; color: #7c2d12; border: 1px solid #f1b765; }
    .badge-high { background: #ffe2e5; color: #7f1d1d; border: 1px solid #f0a0a6; }
    .driver-pill {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        color: #0f172a;
        display: block;
        margin: 8px 0;
        padding: 10px 12px;
        font-weight: 650;
    }
    [data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
        font-weight: 800;
    }
    div[data-testid="stNumberInput"],
    div[data-testid="stSelectbox"],
    div[data-testid="stCheckbox"] {
        color: #0f172a !important;
    }
    input,
    textarea,
    [data-baseweb="input"] input,
    [data-baseweb="select"] *,
    [data-baseweb="checkbox"] * {
        color: #0f172a !important;
        font-weight: 650;
    }
    [data-baseweb="input"],
    [data-baseweb="input"] > div,
    [data-baseweb="input"] div,
    [data-baseweb="select"],
    [data-baseweb="select"] > div,
    [data-baseweb="select"] div {
        background: #ffffff !important;
        border-color: #94a3b8 !important;
    }
    [data-testid="stNumberInput"] input {
        background: #ffffff !important;
        color: #020617 !important;
        caret-color: #005f73 !important;
        font-weight: 800 !important;
    }
    [data-testid="stNumberInput"] button {
        background: #e2e8f0 !important;
        border-left: 1px solid #94a3b8 !important;
        color: #0f172a !important;
        opacity: 1 !important;
    }
    [data-testid="stNumberInput"] button svg,
    [data-testid="stNumberInput"] button path {
        color: #0f172a !important;
        fill: #0f172a !important;
        stroke: #0f172a !important;
        opacity: 1 !important;
    }
    [data-baseweb="select"] span,
    [data-baseweb="select"] svg,
    [data-baseweb="select"] path {
        color: #0f172a !important;
        fill: #0f172a !important;
        stroke: #0f172a !important;
        opacity: 1 !important;
    }
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] label *,
    [data-testid="stCheckbox"] p,
    [data-testid="stCheckbox"] span {
        color: #0f172a !important;
        font-weight: 800 !important;
        opacity: 1 !important;
    }
    .stDataFrame,
    [data-testid="stDataFrame"] {
        color: #0f172a !important;
    }
    .stButton > button,
    div[data-testid="stFormSubmitButton"] button {
        background: #005f73;
        border: 0;
        border-radius: 8px;
        color: #fff;
        font-weight: 850;
        min-height: 46px;
    }
    .stButton > button *,
    div[data-testid="stFormSubmitButton"] button * {
        color: #ffffff !important;
        font-weight: 850 !important;
        opacity: 1 !important;
    }
    .stButton > button:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        background: #004957;
        color: #fff;
    }
    div[data-testid="stAlert"] {
        background: #dbeafe;
        border: 1px solid #93c5fd;
        color: #0f172a;
    }
    div[data-testid="stAlert"] *,
    div[data-testid="stAlert"] p {
        color: #0f172a !important;
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_model_path() -> Path:
    for filename in MODEL_PRIORITY:
        path = MODELS_DIR / filename
        if path.exists():
            return path
    available = sorted(MODELS_DIR.glob("*.pkl"))
    if available:
        return available[0]
    raise FileNotFoundError("No .pkl model file was found in saved_models.")


def load_pickle_or_joblib(path: Path):
    try:
        return joblib.load(path)
    except Exception:
        with path.open("rb") as handle:
            return pickle.load(handle)


@st.cache_resource(show_spinner=False)
def load_model(path_text: str):
    return load_pickle_or_joblib(Path(path_text))


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def modeling_frame(data: pd.DataFrame) -> pd.DataFrame:
    return data.drop(columns=["RowNumber", "CustomerId", "Surname"], errors="ignore")[FEATURE_COLUMNS]


def friendly_feature(name: str) -> str:
    cleaned = name.replace("num__", "").replace("cat__", "")
    if cleaned.startswith("Geography_"):
        return "Geography Segment"
    if cleaned.startswith("Gender_"):
        return "Gender"
    labels = {
        "CreditScore": "Credit Score",
        "NumOfProducts": "Number of Products",
        "HasCrCard": "Has Credit Card",
        "IsActiveMember": "Is Active Member",
        "EstimatedSalary": "Estimated Salary",
    }
    return labels.get(cleaned, cleaned)


def feature_importance(model) -> pd.DataFrame:
    steps = getattr(model, "named_steps", {})
    classifier = steps.get("classifier")
    preprocessor = steps.get("preprocessor")
    if classifier is None or preprocessor is None or not hasattr(classifier, "feature_importances_"):
        return FALLBACK_DRIVERS.copy()
    try:
        names = preprocessor.get_feature_names_out()
        values = classifier.feature_importances_
    except Exception:
        return FALLBACK_DRIVERS.copy()
    if len(names) != len(values):
        return FALLBACK_DRIVERS.copy()
    frame = pd.DataFrame({"Driver": [friendly_feature(name) for name in names], "Importance": values})
    return frame.groupby("Driver", as_index=False)["Importance"].sum().sort_values("Importance", ascending=False)


def style_chart(fig, height=330):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=18, r=18, t=20, b=18),
        font=dict(family="Inter, Segoe UI, Arial", color="#0b1220", size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(color="#0b1220", gridcolor="#d7dee8", linecolor="#94a3b8", tickfont=dict(color="#0b1220"))
    fig.update_yaxes(color="#0b1220", gridcolor="#e2e8f0", linecolor="#94a3b8", tickfont=dict(color="#0b1220"))
    return fig


def risk_level(probability: float) -> tuple[str, str]:
    if probability <= 0.30:
        return "Low Risk", "low"
    if probability <= 0.60:
        return "Medium Risk", "medium"
    return "High Risk", "high"


def retention_action(key: str) -> str:
    if key == "high":
        return "Assign to priority retention campaign and offer personalized loyalty benefits."
    if key == "medium":
        return "Send targeted product offer or engagement campaign."
    return "Maintain regular engagement and monitor activity."


def explanations(customer: dict) -> list[str]:
    reasons = []
    if customer["IsActiveMember"] == 0:
        reasons.append("Customer is inactive")
    if customer["Balance"] >= 100000:
        reasons.append("Customer has a high account balance")
    if customer["NumOfProducts"] == 1:
        reasons.append("Customer uses only one bank product")
    if customer["Age"] >= 50:
        reasons.append("Older customer segment may have higher churn risk")
    if customer["Geography"] == "Germany":
        reasons.append("Germany segment has higher churn risk in the dataset")
    return reasons or ["No major high-risk driver is visible from the entered profile"]


def mini_card(title: str, body: str):
    st.markdown(f'<div class="mini-card"><strong>{title}</strong><span>{body}</span></div>', unsafe_allow_html=True)


def strategy_card(title: str, body: str):
    st.markdown(f'<div class="strategy-card"><strong>{title}</strong><span>{body}</span></div>', unsafe_allow_html=True)


def overview_page(data: pd.DataFrame, model):
    st.markdown('<div class="kicker">Retention intelligence</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">AI Retention Platform</h1>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">AI-powered customer retention intelligence for banks</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="body-copy">Detect customers at risk of leaving, understand the reasons behind churn, and support targeted retention campaigns.</p>',
        unsafe_allow_html=True,
    )

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Customers analyzed", "10,000")
    kpi_cols[1].metric("Churn rate", "20.4%")
    kpi_cols[2].metric("Model AUC", "0.866")
    kpi_cols[3].metric("Churn recall", "65%")

    left, right = st.columns([1.05, 1])
    with left.container(border=True):
        st.subheader("Churn Distribution")
        counts = data["Exited"].map({0: "Stayed", 1: "Churned"}).value_counts().rename_axis("Status").reset_index(name="Customers")
        fig = px.pie(
            counts,
            names="Status",
            values="Customers",
            hole=0.58,
            color="Status",
            color_discrete_map={"Stayed": "#2d6a4f", "Churned": "#ae2012"},
        )
        fig.update_traces(textinfo="percent+label", textposition="inside")
        st.plotly_chart(style_chart(fig), width="stretch")

    with right.container(border=True):
        st.subheader("Top Churn Drivers")
        drivers = feature_importance(model).head(6).sort_values("Importance")
        fig = px.bar(drivers, x="Importance", y="Driver", orientation="h", color="Driver", color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig), width="stretch")

    st.subheader("Priority Customer Queue")
    scored = data.copy()
    scored["Churn Probability"] = model.predict_proba(modeling_frame(scored))[:, 1]
    scored["Risk Level"] = scored["Churn Probability"].map(lambda value: risk_level(value)[0])
    queue = scored.sort_values("Churn Probability", ascending=False).head(8)[
        ["CustomerId", "Geography", "Gender", "Age", "Balance", "NumOfProducts", "IsActiveMember", "Churn Probability", "Risk Level"]
    ]
    queue["Churn Probability"] = (queue["Churn Probability"] * 100).map(lambda value: f"{value:.1f}%")
    st.dataframe(queue, hide_index=True, width="stretch")

    st.subheader("How It Works")
    steps = st.columns(4)
    with steps[0]:
        mini_card("1. Enter or upload customer data", "Capture the customer profile used by the churn model.")
    with steps[1]:
        mini_card("2. Predict churn probability", "Score the customer with the saved trained pipeline.")
    with steps[2]:
        mini_card("3. Identify key risk factors", "Translate model signals into business drivers.")
    with steps[3]:
        mini_card("4. Recommend retention actions", "Route customers into the right retention segment.")


def prediction_page(data: pd.DataFrame, model):
    st.markdown('<div class="kicker">Customer scoring</div>', unsafe_allow_html=True)
    st.title("Customer Risk Prediction")
    st.markdown('<p class="body-copy">Score one customer and convert churn probability into a retention action.</p>', unsafe_allow_html=True)

    geographies = sorted(data["Geography"].dropna().unique().tolist())
    genders = sorted(data["Gender"].dropna().unique().tolist())

    with st.form("prediction_form"):
        row_1 = st.columns(3)
        credit_score = row_1[0].number_input("Credit Score", 300, 900, 650, 1)
        geography = row_1[1].selectbox("Geography", geographies, index=geographies.index("France") if "France" in geographies else 0)
        gender = row_1[2].selectbox("Gender", genders, index=genders.index("Female") if "Female" in genders else 0)

        row_2 = st.columns(3)
        age = row_2[0].number_input("Age", 18, 100, 42, 1)
        tenure = row_2[1].number_input("Tenure", 0, 10, 5, 1)
        balance = row_2[2].number_input("Balance", 0.0, 300000.0, 87500.0, 1000.0)

        row_3 = st.columns(4)
        products = row_3[0].number_input("Number of Products", 1, 4, 1, 1)
        has_card = row_3[1].checkbox("Has Credit Card", value=True)
        active_member = row_3[2].checkbox("Is Active Member", value=False)
        salary = row_3[3].number_input("Estimated Salary", 0.0, 250000.0, 92000.0, 1000.0)

        submitted = st.form_submit_button("Predict Churn Risk", width="stretch")

    if not submitted:
        st.info("Enter a customer profile and run the score to view churn probability, risk drivers, and the recommended retention action.")
        return

    customer = {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": int(has_card),
        "IsActiveMember": int(active_member),
        "EstimatedSalary": salary,
    }
    customer_df = pd.DataFrame([{column: customer[column] for column in FEATURE_COLUMNS}])
    probability = float(model.predict_proba(customer_df)[:, 1][0])
    label, key = risk_level(probability)

    st.markdown(
        f"""
        <div class="risk-result risk-{key}">
            <div class="risk-label">Churn Probability</div>
            <div class="risk-value">{probability * 100:.0f}%</div>
            <span class="badge badge-{key}">{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Why This Customer May Leave")
        for reason in explanations(customer):
            st.markdown(f'<span class="driver-pill">{reason}</span>', unsafe_allow_html=True)
    with right:
        st.subheader("Recommended Retention Action")
        st.markdown(
            f'<div class="action-card"><strong>{label.replace("Risk", "Churn Risk")}</strong><span>{retention_action(key)}</span></div>',
            unsafe_allow_html=True,
        )


def performance_page(model):
    st.markdown('<div class="kicker">Model operations</div>', unsafe_allow_html=True)
    st.title("Model Performance & Retention Strategy")
    st.markdown(
        """
        <p class="body-copy">
        Accuracy alone is not enough because the dataset is imbalanced. The platform focuses on
        recall, F1-score, and ROC-AUC because missing a customer who is likely to leave is more
        expensive than contacting a customer who may stay.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Model Comparison")
    st.dataframe(MODEL_COMPARISON, hide_index=True, width="stretch")

    left, right = st.columns([1.1, 1])
    with left.container(border=True):
        st.subheader("ROC-AUC Chart")
        fig = px.bar(
            MODEL_COMPARISON.sort_values("ROC-AUC"),
            x="ROC-AUC",
            y="Model",
            orientation="h",
            color="Model",
            color_discrete_sequence=PALETTE,
        )
        fig.update_xaxes(range=[0.6, 0.9])
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig, 380), width="stretch")

    with right.container(border=True):
        st.subheader("Confusion Matrix")
        matrix = [[1421, 172], [142, 265]]
        fig = go.Figure(
            go.Heatmap(
                z=matrix,
                x=["Predicted Stay", "Predicted Churn"],
                y=["Actual Stay", "Actual Churn"],
                text=matrix,
                texttemplate="%{text}",
                colorscale=[[0, "#f1f5f9"], [0.5, "#86a9b4"], [1, "#005f73"]],
                showscale=False,
            )
        )
        st.plotly_chart(style_chart(fig, 380), width="stretch")

    with st.container(border=True):
        st.subheader("Feature Importance Chart")
        drivers = feature_importance(model).head(8).sort_values("Importance")
        fig = px.bar(drivers, x="Importance", y="Driver", orientation="h", color="Driver", color_discrete_sequence=PALETTE)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig, 360), width="stretch")

    st.subheader("Retention Strategy")
    row_1 = st.columns(3)
    with row_1[0]:
        strategy_card("High-risk inactive customers", "Personal call and loyalty offer.")
    with row_1[1]:
        strategy_card("High-balance customers", "Premium account benefits.")
    with row_1[2]:
        strategy_card("Customers with one product", "Cross-sell a second product.")
    row_2 = st.columns(2)
    with row_2[0]:
        strategy_card("Older customers", "Personalized relationship manager support.")
    with row_2[1]:
        strategy_card("Germany segment", "Targeted regional campaign.")


def sidebar(model_file: Path) -> str:
    st.sidebar.markdown(
        """
        <div class="brand">
            <div class="brand-title">AI Retention Platform</div>
            <div class="brand-subtitle">Customer churn early-warning system</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        ["Overview Dashboard", "Customer Risk Prediction", "Model Performance & Retention Strategy"],
        label_visibility="collapsed",
    )
    st.sidebar.caption("Active saved model")
    st.sidebar.markdown(f'<div class="model-file">{model_file.name}</div>', unsafe_allow_html=True)
    return page


def main():
    try:
        selected_model = find_model_path()
        model = load_model(str(selected_model))
        data = load_data()
    except Exception as exc:
        st.error(f"Unable to start the platform: {exc}")
        st.stop()

    page = sidebar(selected_model)
    if page == "Overview Dashboard":
        overview_page(data, model)
    elif page == "Customer Risk Prediction":
        prediction_page(data, model)
    else:
        performance_page(model)


if __name__ == "__main__":
    main()
