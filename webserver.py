from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app =  FastAPI()
model = joblib.load("step1/regression.joblib")

class Param(BaseModel):
    size: float
    rooms: int
    is_garden: int

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/predict")
def predict(features: Param):
    size = features.size
    nb_rooms = features.rooms
    is_garden = features.is_garden
    results = model.predict([[size, nb_rooms, is_garden]])
    return {"y_pred": results[0]}