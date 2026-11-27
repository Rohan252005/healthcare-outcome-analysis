
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    layout="wide"
)

# =====================================
# DASHBOARD HEADER
# =====================================

st.title("🏥 Healthcare Analytics Dashboard")

st.caption(
    "Healthcare Outcome Analysis & Risk Stratification | "
    "Data Analytics & Machine Learning Project"
)

st.divider()

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("../Data/Healthcare_Cleaned.csv")

# =====================================
# CREATE FOUR TABS
# =====================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview",
    "📊 Data Insights",
    "🧠 ML Analysis",
    "ℹ️ About"
])


# =====================================
# TAB 1: OVERVIEW
# =====================================

with tab1:

    st.header("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        with st.container(border=True):
            st.metric("👥 Total Patients", len(df))

    with col2:
        with st.container(border=True):
            st.metric(
                "📋 Outcome Categories",
                df["OutcomeName"].nunique()
            )

    with col3:
        with st.container(border=True):
            st.metric(
                "🎂 Average Age",
                f"{df['Age'].mean():.1f}"
            )

    with col4:
        with st.container(border=True):
            st.metric(
                "💰 Average Treatment Cost",
                f"{df['TreatmentCost'].mean():,.2f}"
            )

    st.divider()

    st.subheader("Healthcare Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        height=400
    )


# =====================================
# TAB 2: DATA INSIGHTS
# =====================================

with tab2:

    st.header("📊 Healthcare Data Insights")

    # =================================
    # FILTERS AND PATIENT TABLE
    # =================================

    left_col, right_col = st.columns(
        [1, 1.2],
        gap="medium"
    )

    # LEFT SIDE: FILTERS AND TABLE

    with left_col:

        st.subheader("Patient Data Filters")

        gender_filter = st.selectbox(
            "Select Gender",
            ["All"] + sorted(
                df["Gender"].dropna().unique().tolist()
            )
        )

        outcome_filter = st.selectbox(
            "Select Outcome",
            ["All"] + sorted(
                df["OutcomeName"].dropna().unique().tolist()
            )
        )

        filtered_df = df.copy()

        if gender_filter != "All":
            filtered_df = filtered_df[
                filtered_df["Gender"] == gender_filter
            ]

        if outcome_filter != "All":
            filtered_df = filtered_df[
                filtered_df["OutcomeName"] == outcome_filter
            ]

        st.write(
            f"Showing {len(filtered_df)} patient records"
        )

        # Display selected columns only

        display_columns = [
            "Age",
            "Gender",
            "DiagnosisName",
            "OutcomeName",
            "TreatmentCost",
            "LengthOf Stay"
        ]

        st.dataframe(
            filtered_df[display_columns],
            use_container_width=True,
            height=300
        )

    # =================================
    # RIGHT SIDE: FIRST FOUR CHARTS
    # =================================

    with right_col:

        chart_col1, chart_col2 = st.columns(2)

        # Chart 1: Patient Age Distribution

        with chart_col1:

            with st.container(border=True):

                st.subheader("Patient Age Distribution")

                fig1 = px.histogram(
                    filtered_df,
                    x="Age",
                    nbins=15,
                    title="Distribution of Patient Ages"
                )

                fig1.update_layout(
                    bargap=0.15
                )

                st.plotly_chart(
                    fig1,
                    use_container_width=True,
                    theme="streamlit"
                )

        # Chart 2: Gender Distribution

        with chart_col2:

            with st.container(border=True):

                st.subheader("Patient Gender Distribution")

                gender_count = (
                    filtered_df["Gender"]
                    .value_counts()
                    .reset_index()
                )

                gender_count.columns = [
                    "Gender",
                    "Count"
                ]

                fig2 = px.pie(
                    gender_count,
                    names="Gender",
                    values="Count",
                    hole=0.4
                )

                st.plotly_chart(
                    fig2,
                    use_container_width=True,
                    theme="streamlit"
                )

        # SECOND ROW OF CHARTS

        chart_col3, chart_col4 = st.columns(2)

        # Chart 3: Patient Outcome Distribution

        with chart_col3:

            with st.container(border=True):

                st.subheader("Patient Outcome Distribution")

                outcome_count = (
                    filtered_df["OutcomeName"]
                    .value_counts()
                    .reset_index()
                )

                outcome_count.columns = [
                    "Outcome",
                    "Count"
                ]

                fig3 = px.bar(
                    outcome_count,
                    x="Outcome",
                    y="Count",
                    text="Count",
                    title="Patient Outcome Distribution"
                )

                st.plotly_chart(
                    fig3,
                    use_container_width=True,
                    theme="streamlit"
                )

        # Chart 4: Average Treatment Cost

        with chart_col4:

            with st.container(border=True):

                st.subheader("Average Treatment Cost by Outcome")

                cost_by_outcome = (
                    filtered_df.groupby("OutcomeName")[
                        "TreatmentCost"
                    ]
                    .mean()
                    .reset_index()
                )

                cost_by_outcome.columns = [
                    "Outcome",
                    "Average Treatment Cost"
                ]

                fig4 = px.bar(
                    cost_by_outcome,
                    x="Outcome",
                    y="Average Treatment Cost",
                    text_auto=".2f"
                )

                st.plotly_chart(
                    fig4,
                    use_container_width=True,
                    theme="streamlit"
                )

    # =================================
    # BOTTOM ROW: CHARTS 5 AND 6
    # =================================

    st.divider()

    bottom_col1, bottom_col2 = st.columns(2)

    # Chart 5: Average Hospital Stay

    with bottom_col1:

        with st.container(border=True):

            st.subheader(
                "Average Hospital Stay by Patient Outcome"
            )

            stay_by_outcome = (
                filtered_df.groupby("OutcomeName")[
                    "LengthOf Stay"
                ]
                .mean()
                .reset_index()
            )

            stay_by_outcome.columns = [
                "Outcome",
                "Average Length of Stay"
            ]

            fig5 = px.bar(
                stay_by_outcome,
                x="Outcome",
                y="Average Length of Stay",
                text_auto=".1f"
            )

            st.plotly_chart(
                fig5,
                use_container_width=True,
                theme="streamlit"
            )

    # Chart 6: Patient Outcomes by Diagnosis

    with bottom_col2:

        with st.container(border=True):

            st.subheader(
                "Patient Outcomes by Diagnosis"
            )

            diagnosis_outcome = (
                filtered_df.groupby(
                    ["DiagnosisName", "OutcomeName"]
                )
                .size()
                .reset_index(name="Patient Count")
            )

            fig6 = px.bar(
                diagnosis_outcome,
                x="DiagnosisName",
                y="Patient Count",
                color="OutcomeName",
                barmode="group",
                text_auto=True
            )

            st.plotly_chart(
                fig6,
                use_container_width=True,
                theme="streamlit"
            )


# =====================================
# TAB 3: MACHINE LEARNING ANALYSIS
# =====================================

with tab3:

    st.header("🧠 Machine Learning Analysis")

    # Model Performance Comparison

    st.subheader("Model Performance Comparison")

    model_result = pd.DataFrame({
        "Models": [
            "SVM",
            "Decision Tree",
            "Random Forest",
            "KNN",
            "Gradient Boosting",
            "Logistic Regression"
        ],
        "Macro F1 Score": [
            0.538,
            0.522,
            0.511,
            0.495,
            0.461,
            0.456
        ]
    })

    fig7 = px.bar(
        model_result,
        x="Models",
        y="Macro F1 Score",
        title="Machine Learning Model Comparison",
        text_auto=".3f"
    )

    st.plotly_chart(
        fig7,
        use_container_width=True,
        theme="streamlit"
    )

    st.divider()

    # SVM Confusion Matrix

    st.subheader("SVM Confusion Matrix")

    confusion_matrix = np.array([
        [8, 5, 0],
        [7, 7, 0],
        [4, 3, 6]
    ])

    fig8 = px.imshow(
        confusion_matrix,
        text_auto=True,
        x=[
            "Complicated",
            "Deceased",
            "Recovered"
        ],
        y=[
            "Complicated",
            "Deceased",
            "Recovered"
        ],
        color_continuous_scale="Blues",
        title="SVM Confusion Matrix"
    )

    fig8.update_layout(
        xaxis_title="Predicted Outcome",
        yaxis_title="Actual Outcome"
    )

    st.plotly_chart(
        fig8,
        use_container_width=True,
        theme="streamlit"
    )

    st.divider()

    # Selected Model Summary

    st.subheader(
        "Selected Model: Support Vector Machine (SVM)"
    )

    st.write(
        "SVM was selected because it achieved the highest "
        "Macro F1 Score among the six models evaluated "
        "in this experiment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", "52.5%")

    with col2:
        st.metric("Macro F1 Score", "0.538")

    with col3:
        st.metric("Weighted F1 Score", "0.537")

    st.info(
        "Note: These results are from a small synthetic dataset "
        "and are intended for educational analysis only, "
        "not clinical decisions."
    )


# =====================================
# TAB 4: ABOUT
# =====================================

with tab4:

    st.header("ℹ️ About This Project")

    st.markdown("""
    ### Project Objective

    Analyze healthcare data to identify patterns, explore patient outcomes,
    and evaluate machine learning classification models.

    ### Tools Used

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Plotly
    - Scikit-learn
    - Streamlit

    ### Project Workflow

    1. Data Understanding
    2. Exploratory Data Analysis
    3. Data Validation
    4. Data Cleaning & Feature Engineering
    5. Machine Learning Preparation
    6. Model Training
    7. Model Evaluation
    8. Dashboard Development

    ### Dataset Disclaimer

    This project uses a small synthetic dataset for educational and
    analytical purposes. The results are not clinically validated
    and should not be used for medical diagnosis or treatment decisions.
    """)
