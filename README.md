# 🧪 AI-Enhanced Smart Biodegradable Plastics
### Team Clavis

## 📌 Project Overview
This project predicts the **degradation rate, tensile strength, and environmental safety** of biodegradable plastics using Machine Learning.

It helps reduce laboratory testing time by providing instant predictions based on plastic composition and environmental conditions.

---

## 🚀 Technologies Used

- **Python**
- **NumPy**
- **Pandas**
- **Scikit-Learn**
- **Random Forest (ML Algorithm)**
- **StandardScaler**
- **Joblib**
- **Streamlit**
- **Matplotlib**
- **VS Code**

---

## 🧠 Machine Learning Approach

- Dataset manually curated using realistic scientific ranges
- Random Forest Regressor → Predicts degradation days & tensile strength
- Random Forest Classifier → Predicts environmental safety
- Feature Importance for explainability
- Uncertainty estimation using tree variance

---

## 📊 Inputs

- PLA %
- PHA %
- Starch %
- Additives
- Filler
- Plasticizer
- UV Exposure
- Temperature
- Humidity
- Microbial Activity
- pH

---

## 📈 Outputs

- Predicted Degradation Days
- Predicted Tensile Strength (MPa)
- Environmental Safety (Safe/Unsafe)
- Biodegradation Speed Zone
- Mass-Loss Curve
- Recommended Formulations

---

## 📂 Project Structure

```
smart_biodegradable_plastics/
│
├── app.py
├── train_model.py
├── manual_biodegradable_data.csv
├── models/
│   ├── scaler.joblib
│   ├── deg_model.joblib
│   ├── str_model.joblib
│   └── envclf_model.joblib
└── requirements.txt
```

---

## ▶️ How to Run the Project

### 1️⃣ Install dependencies
```
pip install -r requirements.txt
```

### 2️⃣ Train the model
```
python train_model.py
```

### 3️⃣ Run the app
```
streamlit run app.py
```

---

## 🎯 Key Benefits

- Instant prediction instead of long lab testing
- Faster research & development
- Reduced experimental cost
- Environment-focused formulation design
- Explainable AI approach

---

## 📌 Future Scope

- Integration of real laboratory data
- Larger dataset training
- Deployment on cloud platform
- Advanced SHAP explainability

---

✨ This project demonstrates how AI can accelerate sustainable material innovation.