# CST600 Week 06 — Interpretability Project  
## Heart Disease Risk Classification / Interpretability  

**Dataset:** Heart Disease Cleveland UCI (Kaggle mirror)  
**Source / Link:** [Heart Disease Cleveland UCI Dataset](https://www.kaggle.com/datasets/cherngs/heart-disease-cleveland-uci)  

---

## Project Overview  

This project builds a classification model to predict heart disease risk based on clinical features, and applies interpretability techniques to make model predictions understandable and actionable for clinicians.  

Key components:  
- Data loading & preprocessing (handling numeric + categorical features)  
- Training a tree‑based classifier (Gradient Boosting)  
- Evaluation (accuracy, precision, recall, F1, ROC‑AUC, confusion matrix)  
- Interpretability via:  
  1. Model feature importance  
  2. Permutation importance  
  3. Partial Dependence & ICE plots (for selected clinical features)  

---

## Repository Structure  

cst600-week06-interpretability-heart-disease-kollam/
│
├── data/
│ └── raw/
│ └── heart_cleveland_upload.csv # dataset file
│
├── figures/ # generated interpretability plots
│ ├── model_feature_importance.png
│ ├── permutation_importance.png
│ └── pdp_ice.png
│
├── src/ # Python source code
│ ├── init.py
│ ├── data_load.py # load_data() — loads CSV, checks target
│ ├── preprocess.py # data preprocessing (scaling, encoding)
│ ├── model_train.py # model training pipeline
│ ├── evaluate.py # evaluation metrics
│ ├── interpret.py # interpretability (importance, PDP/ICE)
│ └── main.py # main script — runs load → preprocess → train → eval → interpret
│
├── .gitignore # ignores venv, data, figures, caches
├── requirements.txt # pinned dependencies
└── README.md # this file


---

## Setup Instructions  

1. **Clone / copy** this repository to your local machine.  
2. **Place the dataset**  
   - Download `heart_cleveland_upload.csv` from the dataset link above.  
   - Put it under `data/raw/heart_cleveland_upload.csv`.  
3. **Create a virtual environment**  
   ```bash
   python -m venv .venv


4. Activate the virtual environment

On Windows (PowerShell):

.venv\Scripts\Activate.ps1


On macOS / Linux:

source .venv/bin/activate


5. Install dependencies

pip install -r requirements.txt


6. Run the main script

python src/main.py

Example Output

After running main.py, you will see evaluation metrics printed to the console:

Metrics:
{
    'accuracy': 0.867,
    'precision': 0.917,
    'recall': 0.786,
    'f1': 0.846,
    'roc_auc': 0.926,
    'confusion_matrix': [[30, 2], [6, 22]]
}


Accuracy: 86.7%

Precision: 91.7%

Recall: 78.6%

F1 Score: 84.6%

ROC AUC: 0.926

Confusion Matrix:

[[30, 2],
 [ 6, 22]]

Figures / Visual Interpretability

The following plots are generated and saved to figures/:

Model Feature Importance — model_feature_importance.png
Shows which features the tree-based model considers most important.

Permutation Importance — permutation_importance.png
Shows how model performance changes when each feature is shuffled.

Partial Dependence & ICE Plots — pdp_ice.png
Visualizes the effect of individual features on predicted heart disease risk.

Example insights:

age and thalach (max heart rate) often strongly influence predictions.

chest pain type (cp) shows different risk contributions for each type.

Helps clinicians see how risk changes with feature values.

Notes & Limitations

Dataset is a reprocessed subset of the original Cleveland UCI Heart dataset.

Imputation assumptions, missing values, and class balance should be considered carefully.

Results are for educational/demo purposes only — not validated for clinical use.

Dependencies

Python 3.x

numpy

pandas

scikit-learn

matplotlib