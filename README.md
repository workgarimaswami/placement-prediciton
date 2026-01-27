# Placement Prediction 🚀

Predict student placement using machine learning based on academic and cognitive features. This project demonstrates an end-to-end pipeline from data preprocessing to model deployment.  

---

## Features
- End-to-end data preprocessing and feature selection
- Exploratory Data Analysis (EDA) with visualizations
- Feature scaling with `StandardScaler`
- Train-test split for model validation
- Logistic Regression model for placement prediction
- Accuracy evaluation using `sklearn.metrics`
- Decision boundary visualization using `mlxtend`
- Model saved with `pickle` for deployment  

---

## Tech Stack
- Python
- Pandas & NumPy
- scikit-learn
- matplotlib
- mlxtend
- pickle  

---

## Workflow
1. **Data Preprocessing & EDA** – Handle missing values, visualize relationships, and select features  
2. **Feature Scaling** – Standardize independent variables for stable model performance  
3. **Train-Test Split** – Split the dataset into training and testing sets  
4. **Model Training** – Train Logistic Regression on scaled data  
5. **Model Evaluation** – Evaluate accuracy and visualize decision regions  
6. **Deployment** – Save the trained model with `pickle` for future predictions  

---

## Usage
```python
import pickle

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

# Predict placement for a new student (example: CGPA=8.5, IQ=120)
prediction = model.predict([[8.5, 120]])
print("Placement:", prediction[0])
