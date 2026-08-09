# ============================================================
# STREAMLIT GUI
# PART 1
#
# DEPLOYMENT MODEL LOADING + APPLICATION SETTINGS
#
# IMPORTANT:
# The GUI uses ONLY the deployment models trained using
# the complete available datasets.
#
# Evaluation models from Steps 3, 5 and 7 are NOT used here.
#
# Deployment models:
#   8A -> Classification
#   8B -> Global structural response
#   8C -> Debonding response
# ============================================================


# ============================================================
# IMPORTS
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Structural Connection ML Predictor",

    page_icon="🏗️",

    layout="wide",

    initial_sidebar_state="expanded"

)


# ============================================================
# APPLICATION SETTINGS
# ============================================================

APP_TITLE = (
    "Structural Connection ML Predictor"
)

APP_SUBTITLE = (
    "Finite Element-Based Machine Learning "
    "Prediction Framework"
)


# ============================================================
# DEPLOYMENT MODEL DIRECTORY
# ============================================================

MODEL_DIR = "Deployment_Models"


# ============================================================
# DEPLOYMENT MODEL FILES
# ============================================================

CLASSIFIER_MODEL_FILE = os.path.join(

    MODEL_DIR,

    "Deployment_Classifier.pkl"

)


GLOBAL_MODEL_FILE = os.path.join(

    MODEL_DIR,

    "Deployment_Global_Model.pkl"

)


DEBONDING_MODEL_FILE = os.path.join(

    MODEL_DIR,

    "Deployment_Debonding_Model.pkl"

)


# ============================================================
# FEATURE FILES
# ============================================================

CLASSIFIER_FEATURE_FILE = os.path.join(

    MODEL_DIR,

    "Deployment_Classifier_Features.pkl"

)


GLOBAL_FEATURE_FILE = os.path.join(

    MODEL_DIR,

    "Deployment_Global_Features.pkl"

)


DEBONDING_FEATURE_FILE = os.path.join(

    MODEL_DIR,

    "Deployment_Debonding_Features.pkl"

)


# ============================================================
# EXPECTED INPUT FEATURES
#
# These must remain identical to the training dataset.
# ============================================================

INPUT_COLS = [

    "B",

    "D",

    "S",

    "fc'",

    "tp",

    "S/L",

    "b/B",

    "Enn",

    "Ess",

    "σn",

    "Gc",

    "Ec",

    "Ep",

    "Er",

    "fyp",

    "fyr",

    "fup",

    "fur",

    "εup",

    "εur"

]


# ============================================================
# EXPECTED GLOBAL OUTPUTS
# ============================================================

GLOBAL_OUTPUTS = [

    "Pu",

    "δu",

    "Py",

    "δy"

]


# ============================================================
# EXPECTED DEBONDING OUTPUTS
# ============================================================

DEBONDING_OUTPUTS = [

    "Pdeb",

    "δdeb"

]


# ============================================================
# MODEL LOADING FUNCTION
# ============================================================

@st.cache_resource
def load_deployment_models():

    """
    Load the three deployment models.

    These models are trained using the complete
    available datasets and are intended for
    application/deployment use.
    """

    classifier = joblib.load(

        CLASSIFIER_MODEL_FILE

    )

    global_model = joblib.load(

        GLOBAL_MODEL_FILE

    )

    debonding_model = joblib.load(

        DEBONDING_MODEL_FILE

    )

    return (

        classifier,

        global_model,

        debonding_model

    )


# ============================================================
# FEATURE LOADING FUNCTION
# ============================================================

@st.cache_resource
def load_deployment_features():

    """
    Load feature-name files saved during the
    deployment-model training steps.
    """

    classifier_features = joblib.load(

        CLASSIFIER_FEATURE_FILE

    )

    global_features = joblib.load(

        GLOBAL_FEATURE_FILE

    )

    debonding_features = joblib.load(

        DEBONDING_FEATURE_FILE

    )

    return (

        classifier_features,

        global_features,

        debonding_features

    )


# ============================================================
# CHECK MODEL DIRECTORY
# ============================================================

required_files = [

    CLASSIFIER_MODEL_FILE,

    GLOBAL_MODEL_FILE,

    DEBONDING_MODEL_FILE,

    CLASSIFIER_FEATURE_FILE,

    GLOBAL_FEATURE_FILE,

    DEBONDING_FEATURE_FILE

]


missing_files = [

    file

    for file in required_files

    if not os.path.exists(file)

]


# ============================================================
# STOP APPLICATION IF FILES ARE MISSING
# ============================================================

if missing_files:

    st.error(

        "Required deployment model files are missing."

    )

    st.write(

        "Please make sure the following files exist "
        "inside the `Deployment_Models` folder:"

    )

    for file in missing_files:

        st.code(file)

    st.stop()


# ============================================================
# LOAD MODELS
# ============================================================

try:

    (

        classifier_model,

        global_model,

        debonding_model

    ) = load_deployment_models()


except Exception as e:

    st.error(

        "Unable to load the deployment models."

    )

    st.exception(e)

    st.stop()


# ============================================================
# LOAD FEATURE NAMES
# ============================================================

try:

    (

        classifier_features,

        global_features,

        debonding_features

    ) = load_deployment_features()


except Exception as e:

    st.error(

        "Unable to load the deployment feature definitions."

    )

    st.exception(e)

    st.stop()


# ============================================================
# VERIFY FEATURE CONSISTENCY
# ============================================================

if list(classifier_features) != INPUT_COLS:

    st.error(

        "Classifier feature order does not match "
        "the expected training feature order."

    )

    st.stop()


if list(global_features) != INPUT_COLS:

    st.error(

        "Global-response feature order does not match "
        "the expected training feature order."

    )

    st.stop()


if list(debonding_features) != INPUT_COLS:

    st.error(

        "Debonding-response feature order does not match "
        "the expected training feature order."

    )

    st.stop()


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(

    APP_TITLE

)

st.subheader(

    APP_SUBTITLE

)


# ============================================================
# APPLICATION DESCRIPTION
# ============================================================

st.markdown(

    """
This application uses trained machine-learning models to:

- assess the likelihood of debonding,
- predict global structural responses, and
- predict debonding responses when debonding is predicted.

The prediction models use the same 20 engineering input
parameters and feature definitions used during model development.
"""

)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.markdown("---")

st.subheader(

    "Model Information"

)


col1, col2, col3 = st.columns(3)


with col1:

    st.success(

        "✓ CatBoost Classifier Loaded"

    )


with col2:

    st.success(

        "✓ Extra Trees Global Model Loaded"

    )


with col3:

    st.success(

        "✓ KNN Debonding Model Loaded"

    )


# ============================================================
# MODEL PURPOSE
# ============================================================

with st.expander(

    "Model roles and data usage"

):

    st.markdown(

        """
**Debonding classifier**

CatBoost classification model used to estimate whether
debonding is predicted for the supplied engineering inputs.

**Global response model**

Extra Trees multi-output regression model used to predict:

- Pu
- δu
- Py
- δy

**Debonding response model**

KNN multi-output regression model used to predict:

- Pdeb
- δdeb

when debonding is predicted.

The GUI uses the separate deployment models trained after
the independent model-evaluation workflow. The locked test
sets used for manuscript evaluation are not used as GUI inputs
or as deployment-model training subsets.
"""

    )


# ============================================================
# INPUT DATA NOTICE
# ============================================================

st.info(

    "Please enter engineering parameters using the same "
    "units, definitions, and feature order as the training dataset."

)


# ============================================================
# PART 1 COMPLETED
# ============================================================

st.markdown("---")

st.caption(

    "GUI Part 1 — Deployment models loaded and verified."

)

# ============================================================
# STREAMLIT GUI
# PART 2
#
# ENGINEERING INPUT INTERFACE
#
# IMPORTANT:
# The input names and order must remain identical to the
# training dataset used in Steps 1–8.
# ============================================================


# ============================================================
# INPUT SECTION
# ============================================================

st.markdown("---")

st.header(
    "Engineering Input Parameters"
)

st.write(
    "Enter the geometric, material, interface, "
    "and steel properties of the structural connection."
)


# ============================================================
# GEOMETRY
# ============================================================

st.subheader(
    "Geometry"
)

col1, col2, col3 = st.columns(3)


with col1:

    B = st.number_input(
        "B",
        min_value=0.0001,
        value=300.0,
        step=1.0,
        format="%.3f",
        help="Connection width B."
    )


with col2:

    D = st.number_input(
        "D",
        min_value=0.0001,
        value=500.0,
        step=1.0,
        format="%.3f",
        help="Overall section depth D."
    )


with col3:

    S = st.number_input(
        "S",
        min_value=0.0001,
        value=100.0,
        step=1.0,
        format="%.3f",
        help="Connection/geometric spacing S."
    )


col1, col2, col3 = st.columns(3)


with col1:

    tp = st.number_input(
        "tp",
        min_value=0.0001,
        value=10.0,
        step=0.5,
        format="%.3f",
        help="Steel plate thickness tp."
    )


with col2:

    SL = st.number_input(
        "S/L",
        min_value=0.000001,
        value=0.2000,
        step=0.01,
        format="%.4f",
        help="Geometric ratio S/L."
    )


with col3:

    bB = st.number_input(
        "b/B",
        min_value=0.000001,
        value=0.5000,
        step=0.01,
        format="%.4f",
        help="Width ratio b/B."
    )


# ============================================================
# MATERIAL / INTERFACE
# ============================================================

st.subheader(
    "Material / Interface"
)

col1, col2, col3 = st.columns(3)


with col1:

    fc = st.number_input(
        "fc'",
        min_value=0.0001,
        value=30.0,
        step=1.0,
        format="%.3f",
        help="Concrete compressive strength fc'."
    )


with col2:

    Enn = st.number_input(
        "Enn",
        min_value=0.0001,
        value=100.0,
        step=1.0,
        format="%.3f",
        help="Normal interface stiffness Enn."
    )


with col3:

    Ess = st.number_input(
        "Ess",
        min_value=0.0001,
        value=100.0,
        step=1.0,
        format="%.3f",
        help="Shear interface stiffness Ess."
    )


col1, col2, col3 = st.columns(3)


with col1:

    sigma_n = st.number_input(
        "σn",
        min_value=0.000001,
        value=1.0000,
        step=0.1,
        format="%.4f",
        help="Normal interface stress σn."
    )


with col2:

    Gc = st.number_input(
        "Gc",
        min_value=0.000001,
        value=1.0000,
        step=0.1,
        format="%.4f",
        help="Interface fracture energy Gc."
    )


with col3:

    Ec = st.number_input(
        "Ec",
        min_value=0.0001,
        value=30000.0,
        step=100.0,
        format="%.3f",
        help="Concrete elastic modulus Ec."
    )


# ============================================================
# ELASTIC / YIELD PROPERTIES
# ============================================================

st.subheader(
    "Elastic / Yield Properties"
)

col1, col2, col3 = st.columns(3)


with col1:

    Ep = st.number_input(
        "Ep",
        min_value=0.0001,
        value=200000.0,
        step=1000.0,
        format="%.3f",
        help="Elastic modulus of plate material Ep."
    )


with col2:

    Er = st.number_input(
        "Er",
        min_value=0.0001,
        value=200000.0,
        step=1000.0,
        format="%.3f",
        help="Elastic modulus of reinforcement Er."
    )


with col3:

    fyp = st.number_input(
        "fyp",
        min_value=0.0001,
        value=250.0,
        step=10.0,
        format="%.3f",
        help="Yield strength of plate material fyp."
    )


col1, col2 = st.columns(2)


with col1:

    fyr = st.number_input(
        "fyr",
        min_value=0.0001,
        value=400.0,
        step=10.0,
        format="%.3f",
        help="Yield strength of reinforcement fyr."
    )


with col2:

    fup = st.number_input(
        "fup",
        min_value=0.0001,
        value=400.0,
        step=10.0,
        format="%.3f",
        help="Ultimate strength of plate material fup."
    )


# ============================================================
# ULTIMATE PROPERTIES
# ============================================================

st.subheader(
    "Ultimate Properties"
)

col1, col2, col3 = st.columns(3)


with col1:

    fur = st.number_input(
        "fur",
        min_value=0.0001,
        value=500.0,
        step=10.0,
        format="%.3f",
        help="Ultimate strength of reinforcement fur."
    )


with col2:

    epsilon_up = st.number_input(
        "εup",
        min_value=0.000001,
        value=0.15000,
        step=0.005,
        format="%.5f",
        help="Ultimate strain parameter εup."
    )


with col3:

    epsilon_ur = st.number_input(
        "εur",
        min_value=0.000001,
        value=0.10000,
        step=0.005,
        format="%.5f",
        help="Ultimate strain parameter εur."
    )


# ============================================================
# CREATE INPUT DATAFRAME
#
# VERY IMPORTANT:
# The column names and order here exactly match INPUT_COLS.
# ============================================================

input_data = pd.DataFrame(

    [[

        B,
        D,
        S,
        fc,
        tp,
        SL,
        bB,
        Enn,
        Ess,
        sigma_n,
        Gc,
        Ec,
        Ep,
        Er,
        fyp,
        fyr,
        fup,
        fur,
        epsilon_up,
        epsilon_ur

    ]],

    columns=INPUT_COLS

)


# ============================================================
# INPUT VALIDATION
# ============================================================

input_is_valid = True


# ------------------------------------------------------------
# Check for NaN
# ------------------------------------------------------------

if input_data.isna().any().any():

    st.error(
        "One or more input values are missing."
    )

    input_is_valid = False


# ------------------------------------------------------------
# Check for infinite values
# ------------------------------------------------------------

if not np.isfinite(
    input_data.to_numpy()
).all():

    st.error(
        "Input values must be finite numbers."
    )

    input_is_valid = False


# ------------------------------------------------------------
# Check all values are positive
# ------------------------------------------------------------

if (
    input_data.to_numpy() <= 0
).any():

    st.error(
        "All engineering input parameters must be greater than zero."
    )

    input_is_valid = False


# ============================================================
# INPUT SUMMARY
# ============================================================

st.markdown("---")

st.subheader(
    "Input Summary"
)

st.dataframe(

    input_data.T.rename(
        columns={0: "Input Value"}
    ),

    use_container_width=True

)


# ============================================================
# UNIT / DATASET WARNING
# ============================================================

st.warning(

    "Please verify that all input values use the same "
    "units and definitions as the training dataset. "
    "The model does not automatically convert engineering units."

)


# ============================================================
# PART 2 COMPLETED
# ============================================================

st.caption(
    "GUI Part 2 — Engineering input interface completed."
)

# ============================================================
# STREAMLIT GUI
# PART 3
#
# PREDICTION ENGINE
#
# Deployment models:
#
#   8A -> CatBoost Classifier
#   8B -> Extra Trees Global Response Model
#   8C -> KNN Debonding Response Model
#
# IMPORTANT:
# These are deployment models trained using the complete
# available datasets.
#
# The locked-test evaluation models from Steps 3, 5 and 7
# are NOT used by this GUI.
# ============================================================


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.markdown("---")

st.header(
    "Machine Learning Prediction"
)

st.write(
    "Click the button below to evaluate the entered "
    "engineering parameters."
)


predict_button = st.button(

    "🔍 Run Prediction",

    type="primary",

    use_container_width=True

)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def run_prediction(
    input_df
):

    """
    Run all deployment models using the same 20
    engineering input features used during training.
    """

    # --------------------------------------------------------
    # Ensure correct feature order
    # --------------------------------------------------------

    input_df = input_df[
        INPUT_COLS
    ].copy()


    # --------------------------------------------------------
    # 1. DEBONDING CLASSIFICATION
    # --------------------------------------------------------

    classification_prediction = (

        classifier_model.predict(
            input_df
        )

    )

    classification_prediction = int(
        np.asarray(
            classification_prediction
        ).ravel()[0]
    )


    # --------------------------------------------------------
    # Classification probability
    # --------------------------------------------------------

    classification_probability = None

    if hasattr(
        classifier_model,
        "predict_proba"
    ):

        probability = (

            classifier_model.predict_proba(
                input_df
            )

        )

        probability = np.asarray(
            probability
        )


        # Binary classifier
        if probability.ndim == 2:

            if probability.shape[1] >= 2:

                classification_probability = float(
                    probability[0, 1]
                )

        elif probability.ndim == 1:

            classification_probability = float(
                probability[0]
            )


    # --------------------------------------------------------
    # 2. GLOBAL STRUCTURAL RESPONSE
    #
    # Pu, δu, Py, δy
    # --------------------------------------------------------

    global_prediction = (

        global_model.predict(
            input_df
        )

    )

    global_prediction = np.asarray(
        global_prediction
    )


    # --------------------------------------------------------
    # Ensure 2D output
    # --------------------------------------------------------

    if global_prediction.ndim == 1:

        global_prediction = (
            global_prediction.reshape(1, -1)
        )


    # --------------------------------------------------------
    # Check expected number of outputs
    # --------------------------------------------------------

    if global_prediction.shape[1] != len(
        GLOBAL_OUTPUTS
    ):

        raise ValueError(

            "Global deployment model returned "
            f"{global_prediction.shape[1]} outputs, "
            f"but {len(GLOBAL_OUTPUTS)} were expected."

        )


    # --------------------------------------------------------
    # Convert global prediction to dictionary
    # --------------------------------------------------------

    global_results = {

        GLOBAL_OUTPUTS[i]:
        float(
            global_prediction[0, i]
        )

        for i in range(
            len(GLOBAL_OUTPUTS)
        )

    }


    # --------------------------------------------------------
    # 3. DEBONDING RESPONSE
    #
    # Only interpreted when classifier predicts debonding.
    # --------------------------------------------------------

    debonding_results = None


    if classification_prediction == 1:

        debonding_prediction = (

            debonding_model.predict(
                input_df
            )

        )

        debonding_prediction = np.asarray(
            debonding_prediction
        )


        # ----------------------------------------------------
        # Ensure 2D output
        # ----------------------------------------------------

        if debonding_prediction.ndim == 1:

            debonding_prediction = (

                debonding_prediction.reshape(
                    1,
                    -1
                )

            )


        # ----------------------------------------------------
        # Check expected number of outputs
        # ----------------------------------------------------

        if debonding_prediction.shape[1] != len(
            DEBONDING_OUTPUTS
        ):

            raise ValueError(

                "Debonding deployment model returned "
                f"{debonding_prediction.shape[1]} outputs, "
                f"but {len(DEBONDING_OUTPUTS)} were expected."

            )


        # ----------------------------------------------------
        # Convert to dictionary
        # ----------------------------------------------------

        debonding_results = {

            DEBONDING_OUTPUTS[i]:
            float(
                debonding_prediction[0, i]
            )

            for i in range(
                len(DEBONDING_OUTPUTS)
            )

        }


    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return {

        "classification":
            classification_prediction,

        "classification_probability":
            classification_probability,

        "global":
            global_results,

        "debonding":
            debonding_results

    }


# ============================================================
# RUN PREDICTION
# ============================================================

if predict_button:

    # ========================================================
    # VALIDATION
    # ========================================================

    if not input_is_valid:

        st.error(

            "Prediction cannot be performed because "
            "the input data failed validation."

        )

        st.stop()


    # ========================================================
    # RUN MODELS
    # ========================================================

    try:

        results = run_prediction(
            input_data
        )

    except Exception as e:

        st.error(
            "Prediction failed."
        )

        st.exception(e)

        st.stop()


    # ========================================================
    # EXTRACT RESULTS
    # ========================================================

    debonding_class = (

        results[
            "classification"
        ]

    )

    debonding_probability = (

        results[
            "classification_probability"
        ]

    )

    global_results = (

        results[
            "global"
        ]

    )

    debonding_results = (

        results[
            "debonding"
        ]

    )


    # ========================================================
    # DEBONDING ASSESSMENT
    # ========================================================

    st.markdown("---")

    st.header(
        "Debonding Assessment"
    )


    if debonding_class == 1:

        st.error(
            "⚠️ Debonding Predicted"
        )

        st.write(
            "The classification model predicts that "
            "debonding is present for the supplied "
            "engineering input."
        )

    else:

        st.success(
            "✓ No Debonding Predicted"
        )

        st.write(
            "The classification model predicts that "
            "debonding is not present for the supplied "
            "engineering input."
        )


    # ========================================================
    # DEBONDING PROBABILITY
    # ========================================================

    if debonding_probability is not None:

        st.metric(

            "Predicted Debonding Probability",

            f"{debonding_probability * 100:.2f}%"

        )


    # ========================================================
    # GLOBAL STRUCTURAL RESPONSE
    # ========================================================

    st.markdown("---")

    st.header(
        "Global Structural Response"
    )

    st.write(
        "Predicted global structural response:"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.metric(

            "Pu",

            f"{global_results['Pu']:.3f}"

        )

        st.metric(

            "Py",

            f"{global_results['Py']:.3f}"

        )


    with col2:

        st.metric(

            "δu",

            f"{global_results['δu']:.5f}"

        )

        st.metric(

            "δy",

            f"{global_results['δy']:.5f}"

        )


    # ========================================================
    # GLOBAL RESPONSE TABLE
    # ========================================================

    global_table = pd.DataFrame({

        "Response": [

            "Pu",
            "δu",
            "Py",
            "δy"

        ],

        "Predicted Value": [

            global_results["Pu"],
            global_results["δu"],
            global_results["Py"],
            global_results["δy"]

        ]

    })


    st.dataframe(

        global_table,

        use_container_width=True,

        hide_index=True

    )


    # ========================================================
    # DEBONDING RESPONSE
    # ========================================================

    st.markdown("---")

    st.header(
        "Debonding Response"
    )


    if debonding_results is not None:

        st.warning(

            "Because debonding is predicted, the "
            "debonding-response model has been evaluated."

        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(

                "Pdeb",

                f"{debonding_results['Pdeb']:.3f}"

            )


        with col2:

            st.metric(

                "δdeb",

                f"{debonding_results['δdeb']:.5f}"

            )


        debonding_table = pd.DataFrame({

            "Response": [

                "Pdeb",
                "δdeb"

            ],

            "Predicted Value": [

                debonding_results["Pdeb"],
                debonding_results["δdeb"]

            ]

        })


        st.dataframe(

            debonding_table,

            use_container_width=True,

            hide_index=True

        )


    else:

        st.info(

            "Debonding response prediction was not "
            "performed because the classifier predicted "
            "no debonding."

        )


    # ========================================================
    # INPUT / PREDICTION RECORD
    # ========================================================

    st.markdown("---")

    st.header(
        "Prediction Record"
    )


    prediction_record = input_data.copy()


    prediction_record["Debonding_Prediction"] = (

        debonding_class

    )


    if debonding_probability is not None:

        prediction_record[
            "Debonding_Probability"
        ] = debonding_probability


    for response in GLOBAL_OUTPUTS:

        prediction_record[
            f"Predicted_{response}"
        ] = global_results[
            response
        ]


    if debonding_results is not None:

        for response in DEBONDING_OUTPUTS:

            prediction_record[
                f"Predicted_{response}"
            ] = debonding_results[
                response
            ]


    st.dataframe(

        prediction_record,

        use_container_width=True,

        hide_index=True

    )


    # ========================================================
    # SCIENTIFIC INTERPRETATION NOTICE
    # ========================================================

    st.info(

        """
**Interpretation note**

These predictions are generated by machine-learning
models trained on the available finite-element dataset.
They should be interpreted within the range of the
training data and the engineering definitions used to
construct the dataset.

The application does not replace finite-element analysis,
experimental testing, or engineering judgment.
"""

    )


    # ========================================================
    # PART 3 COMPLETED
    # ========================================================

    st.caption(

        "GUI Part 3 — Prediction engine completed."

    )

# ============================================================
# STREAMLIT GUI
# PART 4
#
# TRAINING-DOMAIN / APPLICABILITY CHECK
#
# Purpose:
#   1. Show whether entered inputs fall within the range
#      of the available training dataset.
#   2. Identify extrapolation risk.
#   3. Improve transparency of the ML prediction.
#
# IMPORTANT:
#   This is NOT a model performance metric.
#   It is an applicability/domain check only.
# ============================================================

st.markdown("---")

st.header(
    "Model Applicability / Input-Domain Check"
)

st.write(
    "The following check compares the entered engineering "
    "parameters with the minimum and maximum values observed "
    "in the complete modelling dataset."
)

st.info(
    """
The machine-learning predictions are most reliable when the
input parameters remain within the range represented in the
training dataset. Inputs outside this range represent
extrapolation and should be interpreted with additional caution.
"""
)


# ============================================================
# LOAD COMPLETE DATASET FOR DOMAIN CHECK
# ============================================================

try:

    domain_df = pd.read_excel(
        "Update_ML.xlsx"
    )

    domain_df.columns = (

        domain_df.columns
        .astype(str)
        .str.replace(
            "\xa0",
            "",
            regex=False
        )
        .str.strip()

    )

    domain_df = domain_df.drop(
        columns=["ID"],
        errors="ignore"
    )


    # --------------------------------------------------------
    # Check that all 20 required features exist
    # --------------------------------------------------------

    missing_domain_features = [

        feature

        for feature in INPUT_COLS

        if feature not in domain_df.columns

    ]


    if len(missing_domain_features) > 0:

        st.warning(

            "Training-domain check could not be completed "
            "because some required features are missing: "
            + ", ".join(
                missing_domain_features
            )

        )

    else:

        domain_data = domain_df[
            INPUT_COLS
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )


        # ====================================================
        # DOMAIN RANGE TABLE
        # ====================================================

        domain_rows = []


        for feature in INPUT_COLS:

            training_min = domain_data[
                feature
            ].min()

            training_max = domain_data[
                feature
            ].max()

            input_value = float(
                input_data.iloc[0][feature]
            )


            # ------------------------------------------------
            # Determine applicability
            # ------------------------------------------------

            inside_range = (

                input_value >= training_min

                and

                input_value <= training_max

            )


            if inside_range:

                status = "Within training range"

            else:

                status = "Outside training range"


            domain_rows.append({

                "Feature": feature,

                "Input Value": input_value,

                "Training Minimum":
                    training_min,

                "Training Maximum":
                    training_max,

                "Status":
                    status

            })


        domain_table = pd.DataFrame(
            domain_rows
        )


        # ====================================================
        # SUMMARY
        # ====================================================

        outside_features = domain_table[
            domain_table["Status"]
            ==
            "Outside training range"
        ]


        inside_count = (

            len(INPUT_COLS)
            -
            len(outside_features)

        )


        outside_count = len(
            outside_features
        )


        st.subheader(
            "Applicability Summary"
        )


        col1, col2 = st.columns(2)


        with col1:

            st.metric(

                "Features within range",

                f"{inside_count} / {len(INPUT_COLS)}"

            )


        with col2:

            st.metric(

                "Features outside range",

                f"{outside_count} / {len(INPUT_COLS)}"

            )


        # ====================================================
        # OVERALL STATUS
        # ====================================================

        if outside_count == 0:

            st.success(

                "✓ All 20 engineering inputs are within "
                "the observed training-data range."

            )

            st.write(

                "The supplied input does not require "
                "feature-wise extrapolation beyond the "
                "minimum and maximum values represented "
                "in the modelling dataset."

            )

        else:

            st.warning(

                "⚠️ One or more engineering inputs fall "
                "outside the observed training-data range."

            )

            st.write(

                "The corresponding prediction involves "
                "feature-wise extrapolation. The prediction "
                "should therefore be interpreted cautiously "
                "and, where appropriate, verified using "
                "finite-element analysis or experimental evidence."

            )


        # ====================================================
        # DOMAIN TABLE
        # ====================================================

        st.subheader(
            "Feature-wise Training-Domain Check"
        )


        display_domain_table = (
            domain_table.copy()
        )


        display_domain_table[
            "Input Value"
        ] = display_domain_table[
            "Input Value"
        ].round(6)


        display_domain_table[
            "Training Minimum"
        ] = display_domain_table[
            "Training Minimum"
        ].round(6)


        display_domain_table[
            "Training Maximum"
        ] = display_domain_table[
            "Training Maximum"
        ].round(6)


        st.dataframe(

            display_domain_table,

            use_container_width=True,

            hide_index=True

        )


        # ====================================================
        # OUT-OF-RANGE FEATURES
        # ====================================================

        if outside_count > 0:

            st.subheader(
                "Out-of-Range Parameters"
            )


            for _, row in outside_features.iterrows():

                st.error(

                    f"**{row['Feature']}** = "
                    f"{row['Input Value']:.6g} "
                    f"is outside the training range "
                    f"[{row['Training Minimum']:.6g}, "
                    f"{row['Training Maximum']:.6g}]."

                )


        # ====================================================
        # SCIENTIFIC INTERPRETATION
        # ====================================================

        st.subheader(
            "Interpretation"
        )


        st.write(

            """
This applicability check is provided to make the
machine-learning prediction process transparent.

Being within the training-data range does not guarantee
prediction accuracy, because the reliability of a prediction
also depends on the multivariate distribution of the input
parameters and the representativeness of the underlying
finite-element database.

Conversely, an input outside the observed range should be
considered an extrapolation case and should be independently
verified before engineering use.
"""

        )


except Exception as e:

    st.warning(
        "Training-domain check could not be completed."
    )

    st.exception(e)


# ============================================================
# GUI PART 4 COMPLETED
# ============================================================

st.caption(
    "GUI Part 4 — Training-domain and model-applicability "
    "check completed."
)

# ============================================================
# STREAMLIT GUI
# PART 5
#
# PREDICTION RECORD + EXPORT
#
# Uses the variables generated directly by PART 3:
#
#   input_data
#   debonding_class
#   debonding_probability
#   global_results
#   debonding_results
#
# No separate prediction-variable names are required.
# ============================================================


# ============================================================
# PREDICTION RECORD
# ============================================================

st.markdown("---")

st.header(
    "Prediction Record"
)

st.write(
    "The current prediction can be exported as a complete "
    "record containing the engineering inputs, machine-learning "
    "outputs, and training-domain applicability information."
)


# ============================================================
# CREATE RECORD ONLY AFTER SUCCESSFUL PREDICTION
# ============================================================

try:

    # ========================================================
    # CHECK THAT PART 3 VARIABLES EXIST
    # ========================================================

    required_variables = [

        "input_data",
        "debonding_class",
        "global_results"

    ]


    missing_variables = [

        variable

        for variable in required_variables

        if variable not in globals()

    ]


    if len(missing_variables) > 0:

        raise NameError(

            "Required Part 3 variables are missing: "
            + ", ".join(missing_variables)

        )


    # ========================================================
    # COPY ENGINEERING INPUTS
    # ========================================================

    prediction_record = input_data.copy()


    # ========================================================
    # DEBONDING CLASSIFICATION
    # ========================================================

    prediction_record[
        "Debonding_Prediction"
    ] = int(
        debonding_class
    )


    # ========================================================
    # DEBONDING PROBABILITY
    # ========================================================

    if debonding_probability is not None:

        prediction_record[
            "Debonding_Probability"
        ] = float(
            debonding_probability
        )

    else:

        prediction_record[
            "Debonding_Probability"
        ] = np.nan


    # ========================================================
    # GLOBAL RESPONSE
    #
    # Pu
    # δu
    # Py
    # δy
    # ========================================================

    for response in GLOBAL_OUTPUTS:

        prediction_record[
            f"Predicted_{response}"
        ] = float(
            global_results[response]
        )


    # ========================================================
    # DEBONDING RESPONSE
    #
    # Pdeb
    # δdeb
    #
    # Only available when debonding is predicted.
    # ========================================================

    for response in DEBONDING_OUTPUTS:

        prediction_record[
            f"Predicted_{response}"
        ] = np.nan


    if debonding_results is not None:

        for response in DEBONDING_OUTPUTS:

            prediction_record[
                f"Predicted_{response}"
            ] = float(
                debonding_results[response]
            )


    # ========================================================
    # TRAINING-DOMAIN CHECK
    #
    # Recalculate independently from the complete dataset.
    #
    # This avoids dependence on variable names from PART 4.
    # ========================================================

    try:

        # ----------------------------------------------------
        # LOAD COMPLETE DATASET
        # ----------------------------------------------------

        domain_df = pd.read_excel(
            "Update_ML.xlsx"
        )


        domain_df.columns = (

            domain_df.columns
            .astype(str)
            .str.replace(
                "\xa0",
                "",
                regex=False
            )
            .str.strip()

        )


        # ----------------------------------------------------
        # CHECK REQUIRED FEATURES
        # ----------------------------------------------------

        missing_domain_features = [

            feature

            for feature in INPUT_COLS

            if feature not in domain_df.columns

        ]


        if len(missing_domain_features) > 0:

            raise ValueError(

                "The following input features are missing "
                "from Update_ML.xlsx: "
                + ", ".join(
                    missing_domain_features
                )

            )


        # ----------------------------------------------------
        # CALCULATE MINIMUM / MAXIMUM
        # ----------------------------------------------------

        domain_min = (
            domain_df[
                INPUT_COLS
            ].min()
        )

        domain_max = (
            domain_df[
                INPUT_COLS
            ].max()
        )


        # ----------------------------------------------------
        # CURRENT INPUT
        # ----------------------------------------------------

        current_values = (

            input_data[
                INPUT_COLS
            ].iloc[0]

        )


        # ----------------------------------------------------
        # FEATURE-WISE CHECK
        # ----------------------------------------------------

        out_of_range_features = []


        for feature in INPUT_COLS:

            value = float(
                current_values[feature]
            )

            minimum = float(
                domain_min[feature]
            )

            maximum = float(
                domain_max[feature]
            )


            if (

                value < minimum

                or

                value > maximum

            ):

                out_of_range_features.append(
                    feature
                )


        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        features_outside = len(
            out_of_range_features
        )

        features_inside = (

            len(INPUT_COLS)
            -
            features_outside

        )


        prediction_record[
            "Features_Within_Training_Range"
        ] = features_inside


        prediction_record[
            "Features_Outside_Training_Range"
        ] = features_outside


        if features_outside == 0:

            prediction_record[
                "Training_Domain_Status"
            ] = (
                "All 20 features within observed range"
            )

        else:

            prediction_record[
                "Training_Domain_Status"
            ] = (
                "Extrapolation detected"
            )


    except Exception as domain_error:

        # ----------------------------------------------------
        # Domain check failed
        # Do not stop the prediction export.
        # ----------------------------------------------------

        prediction_record[
            "Features_Within_Training_Range"
        ] = np.nan


        prediction_record[
            "Features_Outside_Training_Range"
        ] = np.nan


        prediction_record[
            "Training_Domain_Status"
        ] = (
            "Domain check unavailable"
        )


        st.warning(
            "Training-domain information could not "
            "be added to the export record."
        )


        with st.expander(
            "Domain-check diagnostic"
        ):

            st.exception(
                domain_error
            )


    # ========================================================
    # DISPLAY COMPLETE RECORD
    # ========================================================

    st.subheader(
        "Complete Prediction Record"
    )


    st.dataframe(

        prediction_record,

        use_container_width=True,

        hide_index=True

    )


    # ========================================================
    # CSV CREATION
    # ========================================================

    csv_data = prediction_record.to_csv(
        index=False
    )


    # ========================================================
    # DOWNLOAD BUTTON
    # ========================================================

    st.download_button(

        label=(
            "⬇️ Download Prediction Record (CSV)"
        ),

        data=csv_data,

        file_name=(
            "ML_Prediction_Record.csv"
        ),

        mime="text/csv",

        use_container_width=True

    )


    # ========================================================
    # APPLICABILITY STATUS
    # ========================================================

    if (
        "Features_Outside_Training_Range"
        in prediction_record.columns
    ):

        outside_value = prediction_record[
            "Features_Outside_Training_Range"
        ].iloc[0]


        if not pd.isna(outside_value):

            outside_value = int(
                outside_value
            )


            if outside_value == 0:

                st.success(

                    "✓ Prediction record generated "
                    "successfully. All 20 engineering "
                    "inputs are within the observed "
                    "training-data range."

                )

            else:

                st.warning(

                    f"⚠️ Prediction record generated, "
                    f"but {outside_value} engineering "
                    f"input feature(s) are outside the "
                    f"observed training-data range."

                )


    # ========================================================
    # INTERPRETATION NOTE
    # ========================================================

    st.subheader(
        "Interpretation Note"
    )


    st.info(
        """
The exported prediction record provides a traceable
record of the engineering input parameters, debonding
classification result, global structural responses,
conditional debonding responses, and training-domain
applicability status.

Predictions should be interpreted within the modelling
domain represented by the finite-element database.

An input outside the observed training-data range
represents extrapolation and should be independently
verified using finite-element analysis or experimental
evidence before engineering use.

Being within the observed feature-wise range does not
guarantee prediction accuracy because machine-learning
reliability also depends on the multivariate distribution
and representativeness of the training database.

The application does not replace finite-element analysis,
experimental testing, or engineering judgment.
"""
    )


except Exception as e:

    st.error(
        "Prediction record generation failed."
    )

    st.exception(e)


# ============================================================
# PART 5 COMPLETED
# ============================================================

st.caption(
    "GUI Part 5 — Prediction record and CSV export completed."
)

# ============================================================
# STREAMLIT GUI
# PART 6
#
# MULTIVARIATE MODEL-APPLICABILITY CHECK
#
# Method:
# Standardized nearest-neighbour distance
#
# Purpose:
# Determine whether the COMPLETE combination of the 20
# engineering inputs is reasonably represented by the
# finite-element modelling database.
#
# IMPORTANT:
# This is an applicability/domain indicator.
# It is NOT a prediction-accuracy score.
#
# The check uses the complete modelling dataset:
# Update_ML.xlsx
# ============================================================

st.markdown("---")

st.header(
    "Multivariate Model-Applicability Check"
)

st.write(
    """
The feature-wise check above evaluates each engineering
parameter independently. The present check evaluates the
complete 20-dimensional input combination.

The entered point is standardized using the complete
finite-element modelling dataset, and its distance to the
nearest modelling specimen is calculated.

A small nearest-neighbour distance indicates that a similar
combination of engineering parameters exists in the modelling
database. A relatively large distance indicates that the
combination is less represented and should be interpreted
with additional caution.
"""
)


# ============================================================
# ONLY RUN AFTER A SUCCESSFUL PREDICTION
# ============================================================

if "input_data" in globals():

    try:

        # ====================================================
        # LOAD COMPLETE MODELLING DATASET
        # ====================================================

        applicability_df = pd.read_excel(
            "Update_ML.xlsx"
        )


        # ====================================================
        # CLEAN COLUMN NAMES
        # ====================================================

        applicability_df.columns = (

            applicability_df.columns
            .astype(str)
            .str.replace(
                "\xa0",
                "",
                regex=False
            )
            .str.strip()

        )


        # ====================================================
        # CHECK REQUIRED FEATURES
        # ====================================================

        missing_features = [

            feature

            for feature in INPUT_COLS

            if feature not in applicability_df.columns

        ]


        if len(missing_features) > 0:

            raise ValueError(

                "The following required input features "
                "are missing from Update_ML.xlsx: "
                +
                ", ".join(
                    missing_features
                )

            )


        # ====================================================
        # EXTRACT COMPLETE FEATURE DATABASE
        # ====================================================

        X_domain = applicability_df[
            INPUT_COLS
        ].copy()


        # ====================================================
        # CONVERT TO NUMERIC
        # ====================================================

        for feature in INPUT_COLS:

            X_domain[feature] = pd.to_numeric(

                X_domain[feature],

                errors="coerce"

            )


        # ====================================================
        # REMOVE ROWS WITH MISSING INPUT FEATURES
        # ====================================================

        X_domain = X_domain.dropna(
            subset=INPUT_COLS
        ).reset_index(
            drop=True
        )


        # ====================================================
        # CHECK DATABASE SIZE
        # ====================================================

        if len(X_domain) < 3:

            raise ValueError(

                "Insufficient complete modelling specimens "
                "for the multivariate applicability check."

            )


        # ====================================================
        # CURRENT USER INPUT
        # ====================================================

        X_query = input_data[
            INPUT_COLS
        ].copy()


        # ====================================================
        # ENSURE NUMERIC QUERY
        # ====================================================

        for feature in INPUT_COLS:

            X_query[feature] = pd.to_numeric(

                X_query[feature],

                errors="coerce"

            )


        if X_query.isna().any().any():

            raise ValueError(

                "One or more engineering inputs are "
                "not numeric."

            )


        # ====================================================
        # STANDARDIZATION
        #
        # Every feature is standardized using the COMPLETE
        # modelling database.
        # ====================================================

        applicability_scaler = StandardScaler()


        X_domain_scaled = (

            applicability_scaler.fit_transform(
                X_domain
            )

        )


        X_query_scaled = (

            applicability_scaler.transform(
                X_query
            )

        )


        # ====================================================
        # NEAREST-NEIGHBOUR SEARCH
        # ====================================================

        from sklearn.neighbors import NearestNeighbors


        nn_model = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean"
        )


        nn_model.fit(
            X_domain_scaled
        )


        query_distance, query_index = (

            nn_model.kneighbors(
                X_query_scaled
            )

        )


        nearest_distance = float(
            query_distance[0, 0]
        )


        nearest_index = int(
            query_index[0, 0]
        )


        # ====================================================
        # CALCULATE LEAVE-ONE-OUT NEAREST-NEIGHBOUR
        # DISTANCES FOR THE COMPLETE MODELLING DATABASE
        #
        # Each specimen is compared with the nearest OTHER
        # specimen, not itself.
        # ====================================================

        loo_nn_model = NearestNeighbors(
            n_neighbors=2,
            metric="euclidean"
        )


        loo_nn_model.fit(
            X_domain_scaled
        )


        loo_distances, loo_indices = (

            loo_nn_model.kneighbors(
                X_domain_scaled
            )

        )


        # First neighbour = itself
        # Second neighbour = nearest different specimen

        reference_distances = (
            loo_distances[:, 1]
        )


        # ====================================================
        # EMPIRICAL REFERENCE THRESHOLD
        #
        # 95th percentile of leave-one-out nearest-neighbour
        # distances.
        #
        # This is a descriptive applicability threshold,
        # NOT a statistical confidence limit.
        # ====================================================

        reference_threshold = float(

            np.percentile(
                reference_distances,
                95
            )

        )


        # ====================================================
        # PERCENTILE POSITION OF QUERY DISTANCE
        # ====================================================

        distance_percentile = (

            100.0
            *
            np.mean(
                reference_distances
                <=
                nearest_distance
            )

        )


        # ====================================================
        # APPLICABILITY CLASSIFICATION
        # ====================================================

        if nearest_distance <= reference_threshold:

            applicability_status = (
                "Within the empirical multivariate "
                "applicability region"
            )

            status_message = (

                "The entered 20-dimensional input "
                "combination has a nearest-neighbour "
                "distance at or below the 95th-percentile "
                "reference distance observed among the "
                "modelling specimens."

            )

        else:

            applicability_status = (
                "Outside the empirical multivariate "
                "applicability region"
            )

            status_message = (

                "The entered 20-dimensional input "
                "combination has a nearest-neighbour "
                "distance above the 95th-percentile "
                "reference distance observed among the "
                "modelling specimens."

            )


        # ====================================================
        # DISPLAY SUMMARY
        # ====================================================

        st.subheader(
            "Multivariate Applicability Summary"
        )


        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(

                "Nearest Training Distance",

                f"{nearest_distance:.3f}"

            )


        with col2:

            st.metric(

                "95th-Percentile Reference",

                f"{reference_threshold:.3f}"

            )


        with col3:

            st.metric(

                "Reference Percentile",

                f"{distance_percentile:.1f}%"

            )


        # ====================================================
        # STATUS MESSAGE
        # ====================================================

        if nearest_distance <= reference_threshold:

            st.success(
                "✓ " + applicability_status
            )

        else:

            st.warning(
                "⚠️ " + applicability_status
            )


        st.write(
            status_message
        )


        # ====================================================
        # NEAREST TRAINING SPECIMEN
        # ====================================================

        st.subheader(
            "Nearest Modelling Specimen"
        )


        nearest_record = applicability_df.iloc[
            nearest_index
        ].copy()


        nearest_table = pd.DataFrame({

            "Feature": INPUT_COLS,

            "Current Input": [

                float(
                    X_query.iloc[0][feature]
                )

                for feature in INPUT_COLS

            ],

            "Nearest Modelling Value": [

                float(
                    X_domain.iloc[
                        nearest_index
                    ][feature]
                )

                for feature in INPUT_COLS

            ]

        })


        st.dataframe(

            nearest_table,

            use_container_width=True,

            hide_index=True

        )


        # ====================================================
        # OPTIONAL SPECIMEN ID
        # ====================================================

        if "ID" in applicability_df.columns:

            nearest_id = (

                applicability_df.iloc[
                    nearest_index
                ]["ID"]

            )

            st.write(
                f"Nearest modelling specimen ID: **{nearest_id}**"
            )


        # ====================================================
        # DISTANCE INTERPRETATION
        # ====================================================

        st.subheader(
            "Interpretation"
        )


        st.info(
            """
The nearest-neighbour distance is calculated after
standardizing all 20 engineering features using the
complete modelling database.

The reference threshold is the 95th percentile of the
leave-one-out nearest-neighbour distances among the
modelling specimens.

This check evaluates whether the complete combination of
engineering inputs is represented by similar combinations
in the finite-element database.

It does not establish prediction accuracy, uncertainty,
or statistical confidence. A point classified as within
the applicability region may still have prediction error,
while a point outside the region should be treated as an
extrapolation-like case and independently verified.
"""
        )


        # ====================================================
        # ADD RESULTS TO EXPORT RECORD
        #
        # If Part 5 already created prediction_record, append
        # the multivariate applicability information.
        # ====================================================

        if "prediction_record" in globals():

            prediction_record[
                "Nearest_Neighbour_Distance"
            ] = nearest_distance


            prediction_record[
                "95th_Percentile_Reference_Distance"
            ] = reference_threshold


            prediction_record[
                "Multivariate_Distance_Percentile"
            ] = distance_percentile


            prediction_record[
                "Multivariate_Applicability_Status"
            ] = applicability_status


            # ------------------------------------------------
            # UPDATED CSV
            # ------------------------------------------------

            updated_csv = prediction_record.to_csv(
                index=False
            )


            st.download_button(

                label=(
                    "⬇️ Download Complete Prediction "
                    "Record with Multivariate Check"
                ),

                data=updated_csv,

                file_name=(
                    "ML_Prediction_Record_Complete.csv"
                ),

                mime="text/csv",

                use_container_width=True,

                key="download_complete_prediction_record"

            )


        # ====================================================
        # PART 6 COMPLETED
        # ====================================================

        st.caption(
            "GUI Part 6 — Multivariate model-applicability "
            "check completed."
        )


    except Exception as e:

        st.error(
            "Multivariate applicability check failed."
        )

        st.exception(e)


else:

    st.info(
        "Run the machine-learning prediction first to "
        "perform the multivariate applicability check."
    )


# ============================================================
# END OF GUI PART 6
# ============================================================