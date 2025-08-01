from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import logging
from datetime import datetime

app = FastAPI()
model = joblib.load("models/best_model.pkl")

logging.basicConfig(filename="logs/predictions.log", level=logging.INFO)

class Input(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.post("/predict")
def predict(input: Input):
    data = [[
        input.MedInc, input.HouseAge, input.AveRooms, input.AveBedrms,
        input.Population, input.AveOccup, input.Latitude, input.Longitude
    ]]
    prediction = model.predict(data).tolist()
    logging.info(f"{datetime.now()} | Input: {data} | Prediction: {prediction}")
    return {"prediction": prediction}
