# 🫀 PulseGuard — Heart Disease Prediction Intelligence

<p align="center">
  <img src="https://img.shields.io/github/stars/roongtakhushi/PulseGuard?style=for-the-badge&logo=github" alt="GitHub Stars"/>
  <img src="https://img.shields.io/github/forks/roongtakhushi/PulseGuard?style=for-the-badge&logo=github" alt="GitHub Forks"/>
  <img src="https://img.shields.io/github/license/roongtakhushi/PulseGuard?style=for-the-badge" alt="License"/>
  <img src="https://img.shields.io/github/last-commit/roongtakhushi/PulseGuard?style=for-the-badge&logo=git" alt="Last Commit"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/imbalanced--learn-SMOTENC-2563EB?style=for-the-badge" alt="SMOTENC"/>
  <img src="https://img.shields.io/badge/Plotly-Visualizations-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"/>
</p>

> **PulseGuard** is a clinical machine learning platform and interactive Streamlit dashboard for cardiovascular risk prediction, featuring leakage-free Nested 5-Fold Stratified Cross-Validation, hyperparameter optimization, and in-fold `SMOTENC` augmentation across 5 classification algorithms.

> **Disclaimer:** This tool is for educational and research purposes only and is not a substitute for professional medical evaluation.

---

## 🌟 Key Features

- **3-Tab Clinical Dashboard (`app.py`)**:
  - **Overview:** Dataset KPIs (`303` records), best CV accuracy, best ROC-AUC, class distribution (`165` No Disease / `138` Heart Disease), and model accuracy comparison.
  - **Patient Diagnosis:** Interactive 13-feature clinical input form with Low-Risk / High-Risk demos, live probability gauge, and input summary.
  - **Model Analytics:** 5-model leaderboard (`Accuracy`, `Recall`, `Precision`, `F1-Score`, `ROC-AUC`, `OOF Specificity`, and CV Std), interactive charts, out-of-fold Confusion Matrix, and Feature Importance.
- **Leakage-Free ML Pipeline (`ml_experiments.py`)**:
  - Compares **Experiment A (Original Dataset)** vs. **Experiment B (In-Fold SMOTENC Augmentation)** on identical Stratified 5-Fold CV splits.
  - Hyperparameter tuning via inner 3-Fold `RandomizedSearchCV` strictly inside each training fold.
  - Validation folds contain **only original real patients** (`heart.csv`).
  - Automatic selection of the best `(experiment, model)` combination based on mean CV accuracy, ROC-AUC, recall, and CV stability.

---

## 📊 Verified 5-Fold Stratified CV Results

Target mapping: `0` = No Heart Disease (`165` records), `1` = Heart Disease (`138` records).

| Model | Experiment A (Original) Acc / AUC | Experiment B (In-Fold SMOTENC) Acc / Recall / AUC |
| :--- | :---: | :---: |
| **Random Forest** *(Winner)* | `83.17% ± 5.22%` / `0.9135` | **`84.82% ± 6.34%`** / **`79.68%`** / **`0.9213`** |
| **Logistic Regression** | `84.49% ± 4.49%` / `0.8998` | `84.83% ± 5.59%` / `76.83%` / `0.8979` |
| **Gaussian Naive Bayes** | `80.84% ± 6.97%` / `0.8877` | `81.51% ± 5.04%` / `78.94%` / `0.8911` |
| **K-Nearest Neighbors** | `79.84% ± 6.76%` / `0.8930` | `83.17% ± 5.12%` / `76.80%` / `0.8906` |
| **Decision Tree** | `78.22% ± 5.41%` / `0.8087` | `79.52% ± 6.15%` / `70.93%` / `0.8447` |

---

## 📁 Repository Structure

```text
PulseGuard/
├── app.py                     # PulseGuard Streamlit dashboard (Overview, Patient Diagnosis, Model Analytics)
├── ml_experiments.py          # Leakage-free Nested 5-Fold CV + In-Fold SMOTENC experiment pipeline
├── heart.csv                  # Original clinical dataset (303 records, 13 features + target)
├── best_model.joblib          # Saved trained pipelines and winning model bundle
├── experiment_results.json    # Full reproducible CV metrics and best hyperparameters
├── experiment_results.csv     # Tabular CV metrics summary
├── requirements.txt           # Pinned Python dependencies for deployment
├── hd.ipynb                   # Exploratory Jupyter notebook
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/roongtakhushi/PulseGuard.git
cd PulseGuard

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-run the ML experiments & regenerate artifacts
python ml_experiments.py

# 4. Launch the PulseGuard dashboard
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## ☁️ Deployment (Streamlit Community Cloud)

1. Push this repository to `https://github.com/roongtakhushi/PulseGuard`.
2. Go to [share.streamlit.io](https://share.streamlit.io), select `roongtakhushi/PulseGuard`, branch `master`, and main file `app.py`.
3. Click **Deploy**.

---

## 👤 Author

- GitHub: [@roongtakhushi](https://github.com/roongtakhushi)
