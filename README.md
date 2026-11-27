# Healthcare Outcome Analysis & Risk Stratification

## Project Overview
This project explores healthcare patient data to identify patterns in patient demographics, diagnoses, treatment costs, length of stay, and health outcomes.

It combines Exploratory Data Analysis (EDA), data preprocessing, machine learning experiments, and an interactive Streamlit dashboard to present analytical findings.

## Project Objectives
- Analyze patient demographics and healthcare outcomes.
- Explore relationships between diagnoses, treatment costs, and length of stay.
- Prepare and transform data for machine learning.
- Compare multiple machine learning classification models.
- Present insights through an interactive dashboard.

## Technologies Used
- **Python** – Data analysis and preprocessing
- **Pandas & NumPy** – Data manipulation
- **Matplotlib & Seaborn** – Data visualization
- **Scikit-learn** – Machine learning
- **Streamlit** – Interactive dashboard
- **Jupyter Notebook** – Exploratory data analysis

## Project Workflow
1. Data exploration and understanding
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Feature engineering
5. Machine learning model preparation
6. Model training and evaluation
7. Interactive dashboard development

## Machine Learning Models
The following classification models were evaluated:

- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Gradient Boosting
- Logistic Regression

### Model Evaluation

The Support Vector Machine achieved the highest Macro F1-score in this experiment.

| Metric | SVM Result |
|---|---:|
| Accuracy | 52.5% |
| Macro F1-score | 0.538 |
| Weighted F1-score | 0.537 |

SVM and Decision Tree both achieved 52.5% accuracy. SVM was selected based on its slightly higher Macro F1-score.

## Streamlit Dashboard
The dashboard contains four sections:

- **Overview:** Dataset summary and key performance indicators.
- **Data Insights:** Interactive filters, patient data, and visualizations.
- **ML Analysis:** Model comparison and confusion matrix.
- **About:** Project objectives, tools, and workflow.

## Repository Files
- `HealthCare_EDA.ipynb` – Exploratory Data Analysis
- `Healthcare_Cleaned.csv` – Cleaned dataset
- `app.py` – Streamlit dashboard application

## How to Run the Dashboard

Install the required packages:

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn plotly
```

Run the application:

```bash
streamlit run app.py
```

Ensure the dataset path in `app.py` matches the location of `Healthcare_Cleaned.csv` before running the application.

## Project Limitations
- The dataset contains 200 patient records.
- Model performance is based on a small dataset.
- The results are exploratory and should not be treated as clinically validated predictions.
- The project is intended for educational and analytical purposes, not medical diagnosis or treatment.

## Future Improvements
- Work with larger and more diverse datasets.
- Improve model performance through further experimentation.
- Add more interactive dashboard features.
- Explore additional analytical techniques.

---

**Developed by Rohan Shinde**

[GitHub Profile](https://github.com/Rohan252005)
