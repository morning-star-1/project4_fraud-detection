# Architecture

## Overview
- FastAPI app loads a trained scikit-learn model
- Prediction endpoint scores incoming transactions

## Data flow
Request JSON -> feature array -> model.predict_proba -> response JSON

## Key decisions
- Model is loaded at startup for fast inference
- Training script is kept separate in `train.py`
