# AI-Based Predictive Maintenance System

> **Stage 1** — Machine Learning Web Application  
> Predict industrial machine failures before they happen using Random Forest AI.

---

## 📋 Project Overview

This system applies Machine Learning to predict machine failures based on six operational parameters. Built using the **AI4I 2020 Predictive Maintenance Dataset** (10,000 records) from Kaggle.

| Item | Detail |
|---|---|
| **Algorithm** | Random Forest Classifier |
| **Dataset** | AI4I 2020 Predictive Maintenance (Kaggle) |
| **Accuracy** | 98.5% |
| **ROC-AUC** | 0.97 |
| **Backend** | Python + Flask |
| **Database** | SQLite |
| **Frontend** | HTML + CSS + JavaScript + Chart.js |

---

## 🗂 Project Structure

```
predictive-maintenance/
├── data/
│   ├── predictive_maintenance.csv      ← 10,000 record dataset
│   └── test_100_records.csv            ← 100 sample test records
├── models/
│   ├── random_forest_model.pkl         ← trained model
│   └── scaler.pkl                      ← StandardScaler
├── notebooks/
│   └── predictive_maintenance_analysis.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── prediction.py
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── images/
├── templates/
│   ├── index.html        ← Home page
│   ├── prediction.html   ← Input form
│   ├── result.html       ← Prediction result
│   ├── dashboard.html    ← Analytics dashboard
│   ├── history.html      ← Prediction history
│   └── about.html        ← Project info
├── database/
│   └── predictions.db
├── app.py                ← Flask application
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the ML model

```bash
python src/train_model.py
```

### 3. (Optional) Evaluate model performance

```bash
python src/evaluate_model.py
```

### 4. Run the web application

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## 🌐 Web Pages

| Route | Page | Description |
|---|---|---|
| `/` | Home | Hero landing page |
| `/prediction` | Predict | Input form with sliders |
| `/result/<id>` | Result | Animated prediction result |
| `/dashboard` | Dashboard | 5 Chart.js analytics charts |
| `/history` | History | Filterable prediction table + CSV export |
| `/about` | About | Project info and tech stack |

---

## 🤖 ML Algorithm — Random Forest

### Model Comparison Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 96.75% | 0.636 | 0.103 | 0.177 |
| Decision Tree | 98.40% | 0.810 | 0.691 | 0.746 |
| **Random Forest** | **98.50%** | **0.896** | **0.632** | **0.741** |

Random Forest selected as best overall model.

### Input Features

| Feature | Description | Range |
|---|---|---|
| Type | Machine grade (L/M/H) | Categorical |
| Air temperature | Ambient temperature | 295–304 K |
| Process temperature | Machine temperature | 305–314 K |
| Rotational speed | Motor speed | 1168–2886 RPM |
| Torque | Applied torque | 3.8–76.6 Nm |
| Tool wear | Cumulative tool use | 0–253 min |

### Failure Types Detected

- **TWF** — Tool Wear Failure
- **HDF** — Heat Dissipation Failure
- **PWF** — Power Failure
- **OSF** — Overstrain Failure
- **RNF** — Random Failure

---

## 📊 Dataset

- **Source**: [AI4I 2020 Predictive Maintenance Dataset — Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)
- **Records**: 10,000
- **Failure Rate**: ~3.4% (339 failure records)
- **Features**: 14 columns, 6 used for prediction

---

## 🚀 Future Scope — Stage 2

- IoT sensor integration (Raspberry Pi / Arduino)
- Real-time failure alerts via Email/SMS
- Cloud deployment (AWS / Azure)
- Mobile app (React Native / Flutter)
- PostgreSQL database for enterprise scale
- REST API for external integrations

---

## 📦 Requirements

```
flask
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
```

---

## 📝 License

MIT License — Free to use for academic and educational purposes.
