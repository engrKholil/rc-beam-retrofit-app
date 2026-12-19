# ============================================================
# STRUCTURAL CONNECTION ML PREDICTOR
# Complete Streamlit application
#
# Deployment models only:
#   8A: CatBoost debonding classifier
#   8B: Extra Trees global response model
#   8C: Target-specific Extra Trees debonding response models
#
# The GUI does not use the locked-test evaluation models.
# ============================================================

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")


# ============================================================
# 1. APPLICATION AND FILE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Structural Connection ML Predictor",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_TITLE = "Structural Connection ML Predictor"
APP_SUBTITLE = "Finite Element-Based Machine Learning Prediction Framework"

BASE_DIR = Path(__file__).resolve().parent
MODEL_FOLDER = BASE_DIR / "Deployment_Models"

# Prefer the documented Deployment_Models folder. The root fallback
# allows the app to work if the model files are intentionally stored
# beside app.py instead.
MODEL_DIR = MODEL_FOLDER if MODEL_FOLDER.is_dir() else BASE_DIR
DATASET_FILE = BASE_DIR / "Update_ML.xlsx"

MODEL_FILES = {
    "classifier": MODEL_DIR / "Deployment_Classifier.pkl",
    "global": MODEL_DIR / "Deployment_Global_Model.pkl",
    "pdeb": MODEL_DIR / "Deployment_Pdeb_ET_Model.pkl",
    "delta_deb": MODEL_DIR / "Deployment_delta_deb_ET_Model.pkl",
}

FEATURE_FILES = {
    "classifier": MODEL_DIR / "Deployment_Classifier_Features.pkl",
    "global": MODEL_DIR / "Deployment_Global_Features.pkl",
    "pdeb": MODEL_DIR / "Deployment_Pdeb_ET_Features.pkl",
    "delta_deb": MODEL_DIR / "Deployment_delta_deb_ET_Features.pkl",
}

INPUT_COLS = [
    "B", "D", "S", "fc'", "tp", "S/L", "b/B", "Enn", "Ess", "σn",
    "Gc", "Ec", "Ep", "Er", "fyp", "fyr", "fup", "fur", "εup", "εur",
]

GLOBAL_OUTPUTS = ["Pu", "δu", "Py", "δy"]
DEBONDING_OUTPUTS = ["Pdeb", "δdeb"]


# ============================================================
# 2. LOAD DEPLOYMENT MODELS AND FEATURE DEFINITIONS
# ============================================================

@st.cache_resource(show_spinner="Loading deployment models...")
def load_deployment_assets(model_dir_string):
    """Load the four full-data deployment models and feature lists."""
    model_dir = Path(model_dir_string)

    models = {
        "classifier": joblib.load(model_dir / "Deployment_Classifier.pkl"),
        "global": joblib.load(model_dir / "Deployment_Global_Model.pkl"),
        "pdeb": joblib.load(model_dir / "Deployment_Pdeb_ET_Model.pkl"),
        "delta_deb": joblib.load(model_dir / "Deployment_delta_deb_ET_Model.pkl"),
    }

    features = {
        "classifier": joblib.load(model_dir / "Deployment_Classifier_Features.pkl"),
        "global": joblib.load(model_dir / "Deployment_Global_Features.pkl"),
        "pdeb": joblib.load(model_dir / "Deployment_Pdeb_ET_Features.pkl"),
        "delta_deb": joblib.load(model_dir / "Deployment_delta_deb_ET_Features.pkl"),
    }

    return models, features


required_paths = list(MODEL_FILES.values()) + list(FEATURE_FILES.values())
missing_paths = [path for path in required_paths if not path.is_file()]

if missing_paths:
    st.error("Required deployment files are missing.")
    st.write(f"Expected model directory: `{MODEL_DIR}`")
    st.write("Please verify that all eight model and feature files are committed to GitHub.")
    for path in missing_paths:
        st.code(str(path.relative_to(BASE_DIR)) if path.is_relative_to(BASE_DIR) else str(path))
    st.stop()

try:
    models, feature_definitions = load_deployment_assets(str(MODEL_DIR))
except Exception as exc:
    st.error("Unable to load the deployment models or feature definitions.")
    st.exception(exc)
    st.stop()

for model_name, saved_features in feature_definitions.items():
    if list(saved_features) != INPUT_COLS:
        st.error(
            f"{model_name} feature order does not match the required training feature order. "
            "Check the corresponding deployment feature pickle."
        )
        st.stop()

classifier_model = models["classifier"]
global_model = models["global"]
pdeb_model = models["pdeb"]
delta_deb_model = models["delta_deb"]


# ============================================================
# 3. APPLICATION HEADER
# ============================================================

st.title(APP_TITLE)
st.subheader(APP_SUBTITLE)

st.markdown(
    """
This application uses trained machine-learning models to assess the
likelihood of debonding, predict global structural responses, and
predict debonding responses when debonding is predicted.

The models use the same 20 engineering input features and feature
definitions used during model development. The displayed geometric
labels use the physical notation **a** and **Lp/Ls**; internally,
these retain the original training feature names **S** and **S/L**.
"""
)

st.markdown("---")
st.subheader("Model Information")

c1, c2, c3 = st.columns(3)
with c1:
    st.success("✓ CatBoost classifier loaded")
with c2:
    st.success("✓ Extra Trees global model loaded")
with c3:
    st.success("✓ Extra Trees debonding models loaded")

with st.expander("Model roles and data usage"):
    st.markdown(
        """
**Debonding classifier — CatBoost**

Estimates whether debonding is predicted for the supplied engineering inputs.

**Global response model — Extra Trees**

Predicts Pu, δu, Py, and δy using a multi-output regression model.

**Debonding response models — target-specific Extra Trees**

Separate models predict Pdeb and δdeb when the classifier predicts
debonding.

The GUI uses the separate deployment models trained using the complete
available datasets. The locked test sets used for manuscript evaluation
are not used as GUI inputs or as deployment-model training subsets.
"""
    )

st.info(
    "Enter engineering parameters using the same units, definitions, "
    "and feature conventions as the training dataset."
)


# ============================================================
# 4. ENGINEERING INPUT INTERFACE
# ============================================================

st.markdown("---")
st.header("Engineering Input Parameters")
st.write(
    "Enter the geometric, material, interface, and steel properties "
    "of the structural connection."
)

st.subheader("Geometry")
c1, c2, c3 = st.columns(3)

with c1:
    B = st.number_input(
        "B", min_value=0.0001, value=300.0, step=1.0, format="%.3f",
        help="Connection width B.", key="input_B",
    )
with c2:
    D = st.number_input(
        "D", min_value=0.0001, value=500.0, step=1.0, format="%.3f",
        help="Overall section depth D.", key="input_D",
    )
with c3:
    S = st.number_input(
        "a", min_value=0.0001, value=100.0, step=1.0, format="%.3f",
        help="Geometric parameter a (stored internally as training feature S).",
        key="input_S",
    )

c1, c2, c3 = st.columns(3)
with c1:
    tp = st.number_input(
        "tp", min_value=0.0001, value=10.0, step=0.5, format="%.3f",
        help="Steel plate thickness tp.", key="input_tp",
    )
with c2:
    SL = st.number_input(
        "Lp/Ls", min_value=0.000001, value=0.2000, step=0.01, format="%.4f",
        help="Geometric ratio Lp/Ls (stored internally as training feature S/L).",
        key="input_SL",
    )
with c3:
    bB = st.number_input(
        "b/B", min_value=0.000001, value=0.5000, step=0.01, format="%.4f",
        help="Width ratio b/B.", key="input_bB",
    )

st.subheader("Material / Interface")
c1, c2, c3 = st.columns(3)
with c1:
    fc = st.number_input(
        "fc'", min_value=0.0001, value=30.0, step=1.0, format="%.3f",
        help="Concrete compressive strength fc'.", key="input_fc",
    )
with c2:
    Enn = st.number_input(
        "Enn", min_value=0.0001, value=100.0, step=1.0, format="%.3f",
        help="Normal interface stiffness Enn.", key="input_Enn",
    )
with c3:
    Ess = st.number_input(
        "Ess", min_value=0.0001, value=100.0, step=1.0, format="%.3f",
        help="Shear interface stiffness Ess.", key="input_Ess",
    )

c1, c2, c3 = st.columns(3)
with c1:
    sigma_n = st.number_input(
        "σn", min_value=0.000001, value=1.0000, step=0.1, format="%.4f",
        help="Normal interface stress σn.", key="input_sigma_n",
    )
with c2:
    Gc = st.number_input(
        "Gc", min_value=0.000001, value=1.0000, step=0.1, format="%.4f",
        help="Interface fracture energy Gc.", key="input_Gc",
    )
with c3:
    Ec = st.number_input(
        "Ec", min_value=0.0001, value=30000.0, step=100.0, format="%.3f",
        help="Concrete elastic modulus Ec.", key="input_Ec",
    )

st.subheader("Elastic / Yield Properties")
c1, c2, c3 = st.columns(3)
with c1:
    Ep = st.number_input(
        "Ep", min_value=0.0001, value=200000.0, step=1000.0, format="%.3f",
        help="Elastic modulus of plate material Ep.", key="input_Ep",
    )
with c2:
    Er = st.number_input(
        "Er", min_value=0.0001, value=200000.0, step=1000.0, format="%.3f",
        help="Elastic modulus of reinforcement Er.", key="input_Er",
    )
with c3:
    fyp = st.number_input(
        "fyp", min_value=0.0001, value=250.0, step=10.0, format="%.3f",
        help="Yield strength of plate material fyp.", key="input_fyp",
    )

c1, c2 = st.columns(2)
with c1:
    fyr = st.number_input(
        "fyr", min_value=0.0001, value=400.0, step=10.0, format="%.3f",
        help="Yield strength of reinforcement fyr.", key="input_fyr",
    )
with c2:
    fup = st.number_input(
        "fup", min_value=0.0001, value=400.0, step=10.0, format="%.3f",
        help="Ultimate strength of plate material fup.", key="input_fup",
    )

st.subheader("Ultimate Properties")
c1, c2, c3 = st.columns(3)
with c1:
    fur = st.number_input(
        "fur", min_value=0.0001, value=500.0, step=10.0, format="%.3f",
        help="Ultimate strength of reinforcement fur.", key="input_fur",
    )
with c2:
    epsilon_up = st.number_input(
        "εup", min_value=0.000001, value=0.15000, step=0.005, format="%.5f",
        help="Ultimate strain parameter εup.", key="input_epsilon_up",
    )
with c3:
    epsilon_ur = st.number_input(
        "εur", min_value=0.000001, value=0.10000, step=0.005, format="%.5f",
        help="Ultimate strain parameter εur.", key="input_epsilon_ur",
    )

input_data = pd.DataFrame(
    [[
        B, D, S, fc, tp, SL, bB, Enn, Ess, sigma_n,
        Gc, Ec, Ep, Er, fyp, fyr, fup, fur, epsilon_up, epsilon_ur,
    ]],
    columns=INPUT_COLS,
)

input_values = input_data.to_numpy(dtype=float)
input_is_valid = bool(np.isfinite(input_values).all() and (input_values > 0).all())

if not input_is_valid:
    st.error("All engineering input parameters must be finite numbers greater than zero.")

st.markdown("---")
st.subheader("Input Summary")
input_summary = input_data.rename(columns={"S": "a", "S/L": "Lp/Ls"})
st.dataframe(
    input_summary.T.rename(columns={0: "Input Value"}),
    use_container_width=True,
)
st.warning(
    "Verify that all values use the same units and definitions as the "
    "training dataset. The model does not automatically convert engineering units."
)


# ============================================================
# 5. PREDICTION FUNCTION
# ============================================================

def run_prediction(input_df):
    """Run the deployment models with the exact training feature order."""
    model_input = input_df.loc[:, INPUT_COLS].copy()

    class_output = np.asarray(classifier_model.predict(model_input)).reshape(-1)
    if class_output.size != 1:
        raise ValueError("Classifier must return exactly one class for one input row.")
    classification = int(class_output[0])

    probability = None
    if hasattr(classifier_model, "predict_proba"):
        proba = np.asarray(classifier_model.predict_proba(model_input))
        classes = getattr(classifier_model, "classes_", None)
        if proba.ndim == 2 and proba.shape[0] == 1:
            if classes is not None and 1 in list(classes):
                positive_index = list(classes).index(1)
                probability = float(proba[0, positive_index])
            elif proba.shape[1] == 2:
                probability = float(proba[0, 1])

    global_output = np.asarray(global_model.predict(model_input))
    if global_output.ndim == 1:
        global_output = global_output.reshape(1, -1)
    if global_output.shape != (1, len(GLOBAL_OUTPUTS)):
        raise ValueError(
            f"Global model returned shape {global_output.shape}; "
            f"expected (1, {len(GLOBAL_OUTPUTS)})."
        )

    global_results = {
        name: float(global_output[0, index])
        for index, name in enumerate(GLOBAL_OUTPUTS)
    }

    debonding_results = None
    if classification == 1:
        pdeb_output = np.asarray(pdeb_model.predict(model_input)).reshape(-1)
        delta_output = np.asarray(delta_deb_model.predict(model_input)).reshape(-1)
        if pdeb_output.size != 1 or delta_output.size != 1:
            raise ValueError("Each debonding response model must return one value.")
        debonding_results = {
            "Pdeb": float(pdeb_output[0]),
            "δdeb": float(delta_output[0]),
        }

    all_predictions = list(global_results.values())
    if debonding_results is not None:
        all_predictions.extend(debonding_results.values())
    if not np.isfinite(np.asarray(all_predictions, dtype=float)).all():
        raise ValueError("One or more regression models returned a non-finite prediction.")
    if probability is not None and not np.isfinite(probability):
        raise ValueError("Classifier returned a non-finite probability.")

    return {
        "classification": classification,
        "classification_probability": probability,
        "global": global_results,
        "debonding": debonding_results,
    }


# ============================================================
# 6. STATEFUL PREDICTION
#
# Streamlit reruns the script after interactions. Keep the latest
# prediction in session_state and associate it with the exact input
# snapshot. Any changed input invalidates the previous prediction.
# ============================================================

current_input_signature = tuple(float(value) for value in input_values.ravel())

if "prediction_state" not in st.session_state:
    st.session_state.prediction_state = None

saved_state = st.session_state.prediction_state
if saved_state is not None and saved_state["input_signature"] != current_input_signature:
    st.session_state.prediction_state = None
    saved_state = None

st.markdown("---")
st.header("Machine Learning Prediction")
st.write("Click below to evaluate the entered engineering parameters.")

predict_button = st.button(
    "🔍 Run Prediction",
    type="primary",
    use_container_width=True,
    disabled=not input_is_valid,
)

if predict_button:
    try:
        with st.spinner("Running the deployment models..."):
            prediction_results = run_prediction(input_data)
        st.session_state.prediction_state = {
            "input_signature": current_input_signature,
            "input_data": input_data.copy(),
            "results": prediction_results,
        }
        saved_state = st.session_state.prediction_state
        st.success("Prediction completed successfully.")
    except Exception as exc:
        st.session_state.prediction_state = None
        st.error("Prediction failed.")
        st.exception(exc)
        st.stop()

if saved_state is None:
    st.info("Enter the engineering parameters and click **Run Prediction**. A previous result is cleared automatically when an input changes.")
    st.stop()

# Use the saved input and results throughout Parts 3–6.
input_data = saved_state["input_data"].copy()
results = saved_state["results"]

debonding_class = results["classification"]
debonding_probability = results["classification_probability"]
global_results = results["global"]
debonding_results = results["debonding"]


# ============================================================
# 7. DISPLAY PREDICTION RESULTS
# ============================================================

st.markdown("---")
st.header("Debonding Assessment")

if debonding_class == 1:
    st.error("⚠️ Debonding predicted")
    st.write(
        "The classification model predicts the debonding class for "
        "the supplied engineering input."
    )
else:
    st.success("✓ No debonding predicted")
    st.write(
        "The classification model predicts the non-debonding class "
        "for the supplied engineering input."
    )

if debonding_probability is not None:
    st.metric("Predicted Debonding Probability", f"{debonding_probability * 100:.2f}%")

st.markdown("---")
st.header("Global Structural Response")
st.write("Predicted global structural response:")

c1, c2 = st.columns(2)
with c1:
    st.metric("Pu", f"{global_results['Pu']:.3f}")
    st.metric("Py", f"{global_results['Py']:.3f}")
with c2:
    st.metric("δu", f"{global_results['δu']:.5f}")
    st.metric("δy", f"{global_results['δy']:.5f}")

global_table = pd.DataFrame({
    "Response": GLOBAL_OUTPUTS,
    "Predicted Value": [global_results[name] for name in GLOBAL_OUTPUTS],
})
st.dataframe(global_table, use_container_width=True, hide_index=True)

st.markdown("---")
st.header("Debonding Response")

if debonding_results is not None:
    st.warning(
        "Because the classifier predicted debonding, the target-specific "
        "debonding-response models were evaluated."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Pdeb", f"{debonding_results['Pdeb']:.3f}")
    with c2:
        st.metric("δdeb", f"{debonding_results['δdeb']:.5f}")
    st.dataframe(
        pd.DataFrame({
            "Response": DEBONDING_OUTPUTS,
            "Predicted Value": [debonding_results[name] for name in DEBONDING_OUTPUTS],
        }),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info(
        "Debonding response prediction was not performed because the "
        "classifier predicted no debonding."
    )

st.info(
    """
**Interpretation note**

These predictions are generated by machine-learning models trained on
the available finite-element dataset. Interpret them within the range
and engineering definitions represented by that dataset. The application
does not replace finite-element analysis, experimental testing, or
engineering judgment.
"""
)


# ============================================================
# 8. LOAD AND VALIDATE THE MODELLING DATABASE
# ============================================================

@st.cache_data(show_spinner="Reading the modelling database...")
def load_modelling_database(dataset_path, modified_time):
    """Read the Excel database; modified_time invalidates the cache on file changes."""
    del modified_time  # Used as a cache-key input.
    df = pd.read_excel(dataset_path)
    df.columns = (
        df.columns.astype(str)
        .str.replace("\xa0", "", regex=False)
        .str.strip()
    )
    return df


domain_df = None
domain_load_error = None

if not DATASET_FILE.is_file():
    domain_load_error = f"Modelling database not found: {DATASET_FILE.name}"
else:
    try:
        domain_df = load_modelling_database(
            str(DATASET_FILE),
            DATASET_FILE.stat().st_mtime,
        )
        missing_features = [feature for feature in INPUT_COLS if feature not in domain_df.columns]
        if missing_features:
            raise ValueError(
                "Required feature columns are missing from Update_ML.xlsx: "
                + ", ".join(missing_features)
            )
    except Exception as exc:
        domain_load_error = str(exc)
        domain_df = None


# ============================================================
# 9. FEATURE-WISE TRAINING-DOMAIN CHECK (PART 4)
# ============================================================

st.markdown("---")
st.header("Model Applicability / Input-Domain Check")
st.write(
    "This check compares each entered engineering parameter with the "
    "minimum and maximum finite values observed in the modelling database."
)
st.info(
    """
Inputs outside an observed feature range involve feature-wise
extrapolation and should be interpreted with additional caution.
Being within every individual feature range does not guarantee that
the complete multivariate input combination is well represented.
"""
)

domain_table = None
domain_summary = {
    "inside": np.nan,
    "outside": np.nan,
    "outside_features": [],
    "status": "Domain check unavailable",
}

if domain_df is None:
    st.warning("Training-domain check could not be completed.")
    st.caption(domain_load_error or "Unknown database-loading error.")
else:
    numeric_domain = domain_df.loc[:, INPUT_COLS].apply(pd.to_numeric, errors="coerce")
    numeric_values = numeric_domain.to_numpy(dtype=float)
    finite_mask = np.isfinite(numeric_values).all(axis=1)
    valid_domain = numeric_domain.loc[finite_mask].copy()

    if valid_domain.empty:
        st.warning("No complete finite rows were available for the feature-wise domain check.")
    else:
        range_rows = []
        for feature in INPUT_COLS:
            training_min = float(valid_domain[feature].min())
            training_max = float(valid_domain[feature].max())
            input_value = float(input_data.iloc[0][feature])
            inside = training_min <= input_value <= training_max
            range_rows.append({
                "Feature": feature,
                "Input Value": input_value,
                "Training Minimum": training_min,
                "Training Maximum": training_max,
                "Status": "Within training range" if inside else "Outside training range",
            })

        domain_table = pd.DataFrame(range_rows)
        outside_table = domain_table.loc[
            domain_table["Status"] == "Outside training range"
        ].copy()
        outside_features = outside_table["Feature"].tolist()
        outside_count = len(outside_features)
        inside_count = len(INPUT_COLS) - outside_count

        domain_summary = {
            "inside": inside_count,
            "outside": outside_count,
            "outside_features": outside_features,
            "status": (
                "All 20 features within observed range"
                if outside_count == 0
                else "Feature-wise extrapolation detected"
            ),
        }

        st.subheader("Applicability Summary")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Features within range", f"{inside_count} / {len(INPUT_COLS)}")
        with c2:
            st.metric("Features outside range", f"{outside_count} / {len(INPUT_COLS)}")

        if outside_count == 0:
            st.success("✓ All 20 engineering inputs are within their observed training-data ranges.")
        else:
            st.warning(
                f"⚠️ {outside_count} engineering input feature(s) are outside "
                "their observed training-data ranges."
            )

        display_domain_table = domain_table.copy()
        for col in ["Input Value", "Training Minimum", "Training Maximum"]:
            display_domain_table[col] = display_domain_table[col].round(6)
        st.subheader("Feature-wise Training-Domain Check")
        st.dataframe(display_domain_table, use_container_width=True, hide_index=True)

        if outside_count:
            st.subheader("Out-of-Range Parameters")
            for _, row in outside_table.iterrows():
                st.error(
                    f"**{row['Feature']}** = {row['Input Value']:.6g} is outside "
                    f"[{row['Training Minimum']:.6g}, {row['Training Maximum']:.6g}]."
                )

        st.write(
            """
This check evaluates each feature independently. A point may be inside
all individual feature ranges while still being unusual in the joint
20-dimensional feature space. The multivariate check below provides a
complementary measure; neither check establishes prediction accuracy.
"""
        )


# ============================================================
# 10. MULTIVARIATE APPLICABILITY CHECK (PART 6)
#
# Standardized nearest-neighbour distance.
# LOO reference distances are computed by querying the fitted
# NearestNeighbors estimator without passing X; scikit-learn
# excludes each training point from its own neighbour query.
# ============================================================

st.markdown("---")
st.header("Multivariate Model-Applicability Check")
st.write(
    """
The feature-wise check evaluates parameters independently. This check
evaluates the complete combination of the 20 engineering inputs.
Features are standardized using the complete finite modelling database,
and the query's Euclidean distance to its nearest modelling specimen
is calculated.
"""
)

multivariate_results = None

if domain_df is None:
    st.warning("The multivariate applicability check is unavailable because the modelling database could not be loaded.")
else:
    try:
        numeric_domain = domain_df.loc[:, INPUT_COLS].apply(pd.to_numeric, errors="coerce")
        domain_array = numeric_domain.to_numpy(dtype=float)
        valid_mask = np.isfinite(domain_array).all(axis=1)

        # Keep the source rows aligned with the filtered numerical matrix.
        valid_specimens = domain_df.loc[valid_mask].copy()
        X_domain = numeric_domain.loc[valid_mask].copy()

        if len(X_domain) < 3:
            raise ValueError(
                "At least three complete finite modelling specimens are required "
                "for the multivariate applicability check."
            )

        X_query = input_data.loc[:, INPUT_COLS].apply(pd.to_numeric, errors="coerce")
        query_array = X_query.to_numpy(dtype=float)
        if not np.isfinite(query_array).all():
            raise ValueError("The query contains missing or non-finite input values.")

        scaler = StandardScaler()
        X_domain_scaled = scaler.fit_transform(X_domain)
        X_query_scaled = scaler.transform(X_query)

        # Nearest modelling specimen for the user query.
        query_nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        query_nn.fit(X_domain_scaled)
        query_distances, query_indices = query_nn.kneighbors(X_query_scaled)

        nearest_distance = float(query_distances[0, 0])
        nearest_index = int(query_indices[0, 0])

        # Leave-one-out nearest-neighbour distance for every database row.
        # Calling kneighbors() with X=None excludes the point itself.
        loo_nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        loo_nn.fit(X_domain_scaled)
        loo_distances, _ = loo_nn.kneighbors()
        reference_distances = loo_distances[:, 0]

        reference_threshold = float(np.percentile(reference_distances, 95))
        distance_percentile = float(
            100.0 * np.mean(reference_distances <= nearest_distance)
        )

        if nearest_distance <= reference_threshold:
            applicability_status = "Within the empirical multivariate applicability region"
            st.success("✓ " + applicability_status)
        else:
            applicability_status = "Outside the empirical multivariate applicability region"
            st.warning("⚠️ " + applicability_status)

        st.write(
            f"The query's nearest-neighbour distance is **{nearest_distance:.4f}**. "
            f"The 95th-percentile leave-one-out reference distance is "
            f"**{reference_threshold:.4f}**."
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Nearest Training Distance", f"{nearest_distance:.4f}")
        with c2:
            st.metric("95th-Percentile Reference", f"{reference_threshold:.4f}")
        with c3:
            st.metric("Reference Percentile", f"{distance_percentile:.1f}%")

        # Retrieve the actual source row corresponding to the filtered
        # numerical matrix. This avoids the original row-index mismatch.
        nearest_record = valid_specimens.iloc[nearest_index]
        nearest_table = pd.DataFrame({
            "Feature": INPUT_COLS,
            "Current Input": [float(X_query.iloc[0][feature]) for feature in INPUT_COLS],
            "Nearest Modelling Value": [
                float(X_domain.iloc[nearest_index][feature]) for feature in INPUT_COLS
            ],
        })

        st.subheader("Nearest Modelling Specimen")
        st.dataframe(nearest_table, use_container_width=True, hide_index=True)

        if "ID" in valid_specimens.columns:
            st.write(f"Nearest modelling specimen ID: **{nearest_record['ID']}**")
        else:
            st.caption("No ID column was found in Update_ML.xlsx; the nearest row is identified internally.")

        st.info(
            """
The distance is calculated after standardizing all 20 features using
the complete finite modelling database. The reference threshold is the
95th percentile of leave-one-out nearest-neighbour distances among the
modelling specimens. It is a descriptive applicability threshold, not
a statistical confidence limit, prediction interval, uncertainty
estimate, or measure of model accuracy. A point within this region may
still have prediction error; a point outside it should be independently
verified.
"""
        )

        multivariate_results = {
            "distance": nearest_distance,
            "threshold": reference_threshold,
            "percentile": distance_percentile,
            "status": applicability_status,
            "nearest_specimen_id": (
                nearest_record["ID"] if "ID" in valid_specimens.columns else np.nan
            ),
        }

    except Exception as exc:
        st.error("Multivariate applicability check failed.")
        st.exception(exc)


# ============================================================
# 11. COMPLETE PREDICTION RECORD AND SINGLE CSV EXPORT (PART 5)
#
# Constructed once, after both applicability checks. This ensures
# the download includes all available domain information.
# ============================================================

st.markdown("---")
st.header("Complete Prediction Record")
st.write(
    "The export includes the engineering inputs, model outputs, "
    "feature-wise applicability results, and multivariate applicability results."
)

prediction_record = input_data.copy()
prediction_record["Debonding_Prediction"] = int(debonding_class)
prediction_record["Debonding_Probability"] = (
    float(debonding_probability) if debonding_probability is not None else np.nan
)

for response in GLOBAL_OUTPUTS:
    prediction_record[f"Predicted_{response}"] = float(global_results[response])

for response in DEBONDING_OUTPUTS:
    prediction_record[f"Predicted_{response}"] = (
        float(debonding_results[response])
        if debonding_results is not None
        else np.nan
    )

prediction_record["Features_Within_Training_Range"] = domain_summary["inside"]
prediction_record["Features_Outside_Training_Range"] = domain_summary["outside"]
prediction_record["Training_Domain_Status"] = domain_summary["status"]
prediction_record["Out_Of_Range_Features"] = (
    ", ".join(domain_summary["outside_features"])
    if domain_summary["outside_features"]
    else ""
)

if multivariate_results is not None:
    prediction_record["Nearest_Neighbour_Distance"] = multivariate_results["distance"]
    prediction_record["95th_Percentile_Reference_Distance"] = multivariate_results["threshold"]
    prediction_record["Multivariate_Distance_Percentile"] = multivariate_results["percentile"]
    prediction_record["Multivariate_Applicability_Status"] = multivariate_results["status"]
    prediction_record["Nearest_Modelling_Specimen_ID"] = multivariate_results["nearest_specimen_id"]
else:
    prediction_record["Nearest_Neighbour_Distance"] = np.nan
    prediction_record["95th_Percentile_Reference_Distance"] = np.nan
    prediction_record["Multivariate_Distance_Percentile"] = np.nan
    prediction_record["Multivariate_Applicability_Status"] = "Unavailable"
    prediction_record["Nearest_Modelling_Specimen_ID"] = np.nan

st.dataframe(prediction_record, use_container_width=True, hide_index=True)

csv_bytes = prediction_record.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="⬇️ Download Complete Prediction Record (CSV)",
    data=csv_bytes,
    file_name="ML_Prediction_Record_Complete.csv",
    mime="text/csv",
    use_container_width=True,
)

st.info(
    """
**Engineering interpretation**

The exported record provides a traceable summary of the entered
engineering parameters, debonding classification, global responses,
conditional debonding responses, and applicability checks.

The feature-wise range check and multivariate nearest-neighbour check
are screening indicators only. They do not certify model reliability
or replace finite-element analysis, experimental validation, or
engineering judgment.
"""
)

st.caption(
    "GUI completed — deployment prediction, feature-wise domain check, "
    "multivariate applicability check, and complete CSV export."
)
