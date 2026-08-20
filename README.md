# ClaimGuard – AI-Powered Insurance Fraud Detection System

ClaimGuard is my Final Year Project (FYP), developed as an intelligent insurance claim fraud detection system. It combines machine learning, explainable AI, document/image analysis and generative AI to support automated claim risk assessment and fraud investigation.

## Project Overview

Insurance fraud can result in significant financial losses and lengthy manual investigation processes. ClaimGuard provides a web-based system that allows claim information and supporting evidence to be analysed automatically.

The system uses a trained Random Forest model to calculate fraud risk, while SHAP explainability helps identify the factors influencing each prediction. AI services are also used to analyse supporting evidence and generate fraud investigation reports.

## Key Features

- Insurance claim submission and management
- Automated fraud risk scoring
- Random Forest machine learning model
- SHAP-based explainable AI
- Image and document processing
- Optical Character Recognition (OCR)
- AI-generated fraud investigation reports
- Google Sheets integration
- Reviewer dashboard
- FastAPI REST backend
- Web-based user interface

## Technologies Used

### Backend
- Python
- FastAPI
- Uvicorn
- Scikit-learn
- SHAP
- Pandas
- NumPy

### Artificial Intelligence
- Random Forest Classification
- SHAP Explainability
- Google Gemini API
- Groq API
- Google Vision OCR

### Data and Integration
- Google Sheets API
- Google Service Account
- Pickle-based trained ML models

### Frontend
- HTML
- CSS
- JavaScript

## Project Structure

```text
ClaimGuard/
│
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   │
│   ├── models/
│   │   ├── fraud_rf_model.pkl
│   │   └── shap_background.pkl
│   │
│   ├── routers/
│   │   ├── claims.py
│   │   ├── dashboard.py
│   │   ├── files.py
│   │   └── reports.py
│   │
│   └── services/
│       ├── ml_service.py
│       ├── vision_service.py
│       ├── sheets_service.py
│       ├── groq_service.py
│       └── gemini_service_old.py
│
├── webapp/
│   └── index.html
│
├── HOW_TO_RUN.txt
├── .gitignore
└── README.md
