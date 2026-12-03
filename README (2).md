<div align="center">

# 🌸 Iris Flower Classification

### End-to-end exploratory analysis and machine learning on the classic Iris dataset

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Viz-4C9F70)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Test%20Accuracy-100%25-brightgreen)

</div>

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Modeling & Results](#-modeling--results)
- [Key Insights](#-key-insights)
- [Limitations & Honest Notes](#-limitations--honest-notes)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Future Work](#-future-work)

---

## 🔎 Overview

This project classifies iris flowers into three species — **Setosa**, **Versicolor**, and **Virginica** — from four physical measurements. It walks through a complete, reproducible data science workflow: data inspection, EDA, correlation analysis, label encoding, model training, evaluation, inference on a new sample, and model persistence.

**Goal:** build an accurate, interpretable classifier and understand *which* measurements drive species separation.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [UCI Machine Learning Repository – Iris](https://archive.ics.uci.edu/dataset/53/iris) (Fisher, 1936) |
| Samples | 150 (50 per class, perfectly balanced) |
| Features | 4 numeric (all in cm) |
| Target | `Species` – Iris-setosa, Iris-versicolor, Iris-virginica |
| Missing values | None |

| Feature | Description | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| `SepalLengthCm` | Sepal length | 5.84 | 0.83 | 4.3 | 7.9 |
| `SepalWidthCm` | Sepal width | 3.05 | 0.43 | 2.0 | 4.4 |
| `PetalLengthCm` | Petal length | 3.76 | 1.76 | 1.0 | 6.9 |
| `PetalWidthCm` | Petal width | 1.20 | 0.76 | 0.1 | 2.5 |

> One class (Setosa) is linearly separable from the other two; Versicolor and Virginica overlap slightly.

<p align="center">
  <img src="" width="45%" alt="Class distribution">
</p>

---

## 🔁 Project Workflow

```mermaid
flowchart LR
    A[Load Iris.csv] --> B[Clean & Inspect<br/>drop Id, check nulls]
    B --> C[EDA<br/>distributions, pairplot,<br/>correlations]
    C --> D[Label Encoding]
    D --> E[Train/Test Split<br/>80/20, seed=42]
    E --> F[Logistic Regression<br/>+ Random Forest]
    F --> G[Evaluation<br/>accuracy, confusion matrix,<br/>classification report]
    G --> H[Predict new flower<br/>& save model .pkl]
```

---

## 🧪 Exploratory Data Analysis

### Feature distributions by species
Petal measurements form clearly separated clusters, while sepal measurements overlap considerably.

<p align="center">
  <img src="images/02_feature_distributions.png" width="85%" alt="Feature distributions">
</p>

### Pairplot
Setosa (green) is isolated in every petal-based view. Versicolor (orange) and Virginica (red) overlap only at the boundary.

<p align="center">
  <img src="https://github.com/mrs-0403/Iris_Flower_Species_Classifier/blob/main/WhatsApp%20Image%202026-12-03%20at%2020.16.14.jpeg?raw=true" width="85%" alt="Pairplot">
</p>

### Spread per species

<p align="center">
  <img src="images/05_violin_plots.png" width="95%" alt="Violin plots">
</p>

### Correlation analysis
`PetalLengthCm` and `PetalWidthCm` are almost perfectly correlated (**r = 0.96**), and both correlate strongly with `SepalLengthCm` (r ≈ 0.82–0.87). `SepalWidthCm` is weakly and negatively correlated with the others.

<p align="center">
  <img src="https://github.com/mrs-0403/Iris_Flower_Species_Classifier/blob/main/Heatmap.png?raw=true" width="55%" alt="Correlation heatmap">
</p>

> ⚠️ The correlation matrix is computed on the pooled data. Within each species, correlations are weaker, so don't read the heatmap as proof that a feature is redundant for classification.

---

## 🤖 Modeling & Results

**Setup:** label-encoded target, 80/20 train/test split (`random_state=42`), 120 training and 30 test samples.

### Hold-out performance (from the notebook)

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Logistic Regression | 97.5% | **100%** |
| Random Forest | – | **100%** |

**Logistic Regression – classification report (test set, n = 30)**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Setosa | 1.00 | 1.00 | 1.00 | 10 |
| Versicolor | 1.00 | 1.00 | 1.00 | 9 |
| Virginica | 1.00 | 1.00 | 1.00 | 11 |

<p align="center">
  <img src="https://github.com/mrs-0403/Iris_Flower_Species_Classifier/blob/main/Confusion%20Metrix.png?raw=true" width="45%" alt="Confusion matrix">
</p>

### Cross-validated comparison (more reliable than a single split)

A 30-sample test set is small, so a perfect score has a wide uncertainty band. To get a more trustworthy estimate, models were also compared with **10-fold stratified cross-validation**:

| Model | Mean CV Accuracy | Std |
|---|---|---|
| Logistic Regression | 95.3% | ±5.2% |
| Random Forest | 95.3% | ±5.2% |
| SVM (RBF) | 96.0% | ±4.4% |
| KNN (k=5) | 96.0% | ±5.3% |

<p align="center">
  <img src="https://github.com/mrs-0403/Iris_Flower_Species_Classifier/blob/main/WhatsApp%20Image%202026-12-03%20at%2020.16.13.jpeg?raw=true" width="65%" alt="Model comparison">
</p>

All four models perform similarly at roughly **95–96%**, which is the realistic expectation for this dataset.

### What drives the predictions?

<p align="center">
  <img src="images/08_feature_importance.png" width="90%" alt="Feature importance and coefficients">
</p>

Random Forest assigns about **86% of total importance to the two petal features** (petal length ≈ 0.44, petal width ≈ 0.42).

### Class separation in 2D (PCA)

The first two principal components capture about **96% of the variance** and show the class structure clearly.

<p align="center">
  <img src="https://github.com/mrs-0403/Iris_Flower_Species_Classifier/blob/main/WhatsApp%20Image%202026-12-03%20at%2020.16.13%20(1).jpeg?raw=true" width="65%" alt="PCA decision regions">
</p>

### Inference example

```python
new_flower = [[5.1, 3.5, 1.4, 0.2]]   # SepalL, SepalW, PetalL, PetalW
model.predict(new_flower)              # -> [0]  (Iris-setosa)
```

---

## 💡 Key Insights

1. **Petal size is the strongest signal.** Petal length and width separate species far better than sepal dimensions.
2. **Setosa is trivially separable**; nearly all classification error comes from the Versicolor/Virginica boundary.
3. **Simple models are enough.** Logistic Regression matches Random Forest, so the more interpretable model is the better choice here.
4. **Features are highly collinear** (petal length vs. width, r = 0.96). That is fine for prediction but worth remembering when interpreting linear coefficients.

---

## ⚠️ Limitations & Honest Notes

- The **100% test accuracy comes from a single 30-sample split** and should not be read as expected real-world performance; cross-validation gives about 95–96%.
- Iris is a small, clean, well-studied benchmark, so results won't transfer directly to messier data.
- The notebook trains on unscaled features with default hyperparameters and does no tuning. The cross-validated comparison above adds scaling for SVM/KNN/Logistic Regression.
- The saved `iris_model.pkl` loads with `pickle`. Only load pickle files you trust, and use the same scikit-learn version.

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. (Optional) create a virtual environment
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add Iris.csv to the project root (UCI / Kaggle version), then launch
jupyter notebook Iris_Dataset.ipynb
```

### Load the saved model

```python
import pickle
model = pickle.load(open("iris_model.pkl", "rb"))
species = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}
print(species[model.predict([[6.3, 2.9, 5.6, 1.8]])[0]])
```

---

## 📁 Project Structure

```
├── Iris_Dataset.ipynb      # Full analysis notebook
├── Iris.csv                # Dataset (add this file)
├── iris_model.pkl          # Trained Logistic Regression model (generated by notebook)
├── requirements.txt
├── images/                 # Figures used in this README
└── README.md
```

---

## 🔮 Future Work

- Hyperparameter tuning with `GridSearchCV` and nested cross-validation
- Scikit-learn `Pipeline` with scaling for cleaner, leakage-free preprocessing
- Add learning curves and calibration plots
- Deploy as a small Streamlit or Flask app for live predictions
- Replace pickle with `joblib` or ONNX for safer model serialization

---

## 🤝 Contributing & License

Suggestions and pull requests are welcome. Released under the **MIT License**.

<div align="center">

⭐ If you found this useful, consider starring the repo!

</div>
