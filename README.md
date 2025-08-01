# MLOps Project: Housing Price Prediction API

## ✅ Features
- ML training with MLflow logging
- FastAPI for predictions
- Docker container
- GitHub Actions CI/CD
- Logging of predictions

## 🚀 Usage

### Training
```bash
python train.py
```

### Run API locally
```bash
uvicorn api.main:app --reload
```

### Run with Docker
```bash
docker build -t mlops-api .
docker run -p 8000:8000 mlops-api
```

### Send Predict Request
```bash
curl -X POST http://127.0.0.1:8000/predict \
 -H "Content-Type: application/json" \
 -d '{
  "MedInc": 8.5,
  "HouseAge": 20,
  "AveRooms": 5.0,
  "AveBedrms": 1.0,
  "Population": 300,
  "AveOccup": 2.8,
  "Latitude": 36.2,
  "Longitude": -121.9
}'
```
