# Task20_AIML - End-to-End ML Pipeline Deployment

## 📌 Overview

This project demonstrates an end-to-end Machine Learning pipeline deployed using Flask.

A Random Forest Classifier is trained on the Titanic dataset and exposed through REST APIs for real-time prediction.

---

## Features

- Data Preprocessing
- Random Forest Classification
- Pipeline using Scikit-learn
- Model Serialization with Joblib
- Flask REST API
- Health Check Endpoint
- Prediction Endpoint
- JSON Input Validation
- Error Handling

---

## Tech Stack

- Python
- Flask
- Pandas
- Scikit-learn
- Joblib

---

## Project Structure

```
Task20_AIML
│
├── app.py
├── train.py
├── test_api.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data
│   └── titanic.csv
│
├── model
│   └── model.pkl
│
└── screenshots
```

---

## Installation

```bash
git clone <repo-url>

cd Task20_AIML

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt
```

---

## Train Model

```bash
python train.py
```

---

## Run Flask API

```bash
python app.py
```

---

## Test API

```bash
python test_api.py
```

---

## API Endpoints

### Home

GET

```
/
```

---

### Health

GET

```
/health
```

---

### Prediction

POST

```
/predict
```

Sample JSON

```json
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S"
}
```

---

## Output

```json
{
  "prediction": 0,
  "confidence": "92%"
}
```

---

## Author

Abhishek Kakarwal
