# SUPPORT VECTOR REGRESSION (SVR) ON IRIS DATASET
# INTERMEDIATE LEVEL STREAMLIT PROJECT

# =========================================================
# STEP 1 - IMPORT LIBRARIES
# =========================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SVR Dashboard",
    page_icon="📊",
    layout="wide"
)

# =========================================================
# LOAD CUSTOM CSS
# =========================================================

def load_css(css_file):
    with open(css_file) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# =========================================================
# APPLICATION TITLE
# =========================================================

st.title("📊 Support Vector Regression on Iris Dataset")

st.markdown("""
This dashboard demonstrates the implementation of Support Vector Regression (SVR)
using the Iris dataset.

### Workflow Included
- Dataset Loading
- Data Cleaning
- Preprocessing
- Exploratory Data Analysis
- Feature Scaling
- SVR Model Training
- Predictions
- Model Evaluation
- Visualization
""")

# =========================================================
# STEP 2 - LOAD DATASET
# =========================================================

st.header("📂 Step 1 : Load Dataset")

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target

# Rename columns
df.columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
    "target"
]

# =========================================================
# DATASET PREVIEW
# =========================================================

st.subheader("Dataset Preview")

st.dataframe(
    df.head(10),
    use_container_width=True
)

# =========================================================
# DATASET METRICS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Features", df.shape[1] - 1)

# =========================================================
# STEP 3 - DATA CLEANING
# =========================================================

st.header("🧹 Step 2 : Data Cleaning")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

with col2:

    st.subheader("Duplicate Records")

    duplicates = df.duplicated().sum()

    st.write(f"Duplicate Rows : {duplicates}")

# Remove duplicates
df.drop_duplicates(inplace=True)

st.success("✅ Data Cleaning Completed Successfully")

# =========================================================
# STEP 4 - DATA PREPROCESSING
# =========================================================

st.header("⚙️ Step 3 : Data Preprocessing")

st.markdown("""
### Feature Selection

#### Independent Variables (X)
- Sepal Length
- Sepal Width

#### Dependent Variable (Y)
- Petal Length
""")

X = df[[
    "sepal_length",
    "sepal_width"
]]

y = df["petal_length"]

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

st.success("Feature Scaling Applied Successfully")

# =========================================================
# STEP 5 - EXPLORATORY DATA ANALYSIS
# =========================================================

st.header("📊 Step 4 : Exploratory Data Analysis")

# =========================================================
# STATISTICAL SUMMARY
# =========================================================

st.subheader("Statistical Summary")

st.dataframe(
    df.describe(),
    use_container_width=True
)

# =========================================================
# FEATURE DISTRIBUTION
# =========================================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("Feature Distribution")

    fig1, ax1 = plt.subplots(figsize=(7, 4))

    sns.histplot(
        df["petal_length"],
        kde=True,
        bins=20,
        color="purple",
        ax=ax1
    )

    ax1.set_xlabel("Petal Length")

    st.pyplot(fig1)

with col2:

    st.subheader("Scatter Plot")

    fig2, ax2 = plt.subplots(figsize=(7, 4))

    sns.scatterplot(
        x="sepal_length",
        y="petal_length",
        hue="target",
        palette="viridis",
        data=df,
        ax=ax2
    )

    st.pyplot(fig2)

# =========================================================
# PAIRPLOT VISUALIZATION
# =========================================================

st.subheader("Pairplot Visualization")

pairplot_fig = sns.pairplot(
    df,
    hue="target",
    palette="coolwarm"
)

st.pyplot(pairplot_fig)

# =========================================================
# CORRELATION MATRIX
# =========================================================

st.subheader("Correlation Heatmap")

fig3, ax3 = plt.subplots(figsize=(8, 5))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    ax=ax3
)

st.pyplot(fig3)

# =========================================================
# STEP 6 - SAVE PROCESSED DATASET
# =========================================================

st.header("💾 Step 5 : Save Processed Dataset")

df.to_csv(
    "processed_iris.csv",
    index=False
)

st.success("Processed dataset saved successfully as 'processed_iris.csv'")

# =========================================================
# STEP 7 - TRAIN TEST SPLIT
# =========================================================

st.header("✂️ Step 6 : Train Test Split")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Training Samples",
        X_train.shape[0]
    )

with col2:
    st.metric(
        "Testing Samples",
        X_test.shape[0]
    )

# =========================================================
# STEP 8 - MODEL TRAINING
# =========================================================

st.header("🤖 Step 7 : Model Training")

model = SVR(
    kernel="rbf",
    C=100,
    gamma=0.1,
    epsilon=0.1
)

model.fit(
    X_train,
    y_train
)

st.success("SVR Model Trained Successfully")

# =========================================================
# MODEL PARAMETERS
# =========================================================

st.subheader("Model Hyperparameters")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Kernel", "RBF")

with col2:
    st.metric("C Value", "100")

with col3:
    st.metric("Gamma", "0.1")

# =========================================================
# STEP 9 - PREDICTIONS
# =========================================================

st.header("📌 Step 8 : Predictions")

y_pred = model.predict(X_test)

prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

st.dataframe(
    prediction_df.head(10),
    use_container_width=True
)

# =========================================================
# STEP 10 - MODEL EVALUATION
# =========================================================

st.header("📉 Step 9 : Model Evaluation")

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "MAE",
        round(mae, 4)
    )

with col2:
    st.metric(
        "MSE",
        round(mse, 4)
    )

with col3:
    st.metric(
        "RMSE",
        round(rmse, 4)
    )

with col4:
    st.metric(
        "R² Score",
        round(r2, 4)
    )

# =========================================================
# STEP 11 - ACTUAL VS PREDICTED
# =========================================================

st.header("📈 Step 10 : Actual vs Predicted Visualization")

fig4, ax4 = plt.subplots(figsize=(9, 5))

ax4.plot(
    y_test.values,
    label="Actual Values",
    linewidth=2
)

ax4.plot(
    y_pred,
    label="Predicted Values",
    linewidth=2
)

ax4.set_xlabel("Samples")
ax4.set_ylabel("Petal Length")

ax4.legend()

ax4.grid(True)

st.pyplot(fig4)

# =========================================================
# REGRESSION SCATTER PLOT
# =========================================================

st.subheader("Regression Performance Plot")

fig5, ax5 = plt.subplots(figsize=(7, 5))

ax5.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

ax5.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

ax5.set_xlabel("Actual Values")
ax5.set_ylabel("Predicted Values")

ax5.grid(True)

st.pyplot(fig5)

# =========================================================
# STEP 12 - USER PREDICTION
# =========================================================

st.header("🎯 Step 11 : Predict Petal Length")

col1, col2 = st.columns(2)

with col1:

    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.5
    )

with col2:

    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.0
    )

# Prepare input
user_input = np.array([
    [
        sepal_length,
        sepal_width
    ]
])

# Scale input
scaled_input = scaler.transform(user_input)

# Predict
prediction = model.predict(scaled_input)[0]

# =========================================================
# DISPLAY PREDICTION
# =========================================================

st.markdown(
    f"""
    <div class="prediction-box">
        Predicted Petal Length : {prediction:.2f}
    </div>
    """,
    unsafe_allow_html=True
)