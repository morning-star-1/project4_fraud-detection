# Fraud Detection API

Fraud Detection API is a FastAPI service that scores credit card transactions using a trained scikit-learn model.

## Quickstart
### Prerequisites
- Python 3.11+

### Run locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Send a sample request (fields are V1..V28, Time, Amount):
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"Time":0,"V1":0,"V2":0,"V3":0,"V4":0,"V5":0,"V6":0,"V7":0,"V8":0,"V9":0,"V10":0,"V11":0,"V12":0,"V13":0,"V14":0,"V15":0,"V16":0,"V17":0,"V18":0,"V19":0,"V20":0,"V21":0,"V22":0,"V23":0,"V24":0,"V25":0,"V26":0,"V27":0,"V28":0,"Amount":0}'
```

### Retrain the model (optional)
```bash
python train.py
```

## Tests
```bash
python -m unittest discover -s tests
```
