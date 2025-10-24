import joblib
import os
from fastapi import FastAPI
from pydantic import BaseModel


class ClientData(BaseModel):
    age: int
    income: float
    education: bool
    work: bool
    car: bool


app = FastAPI()
model_path = os.path.join("data", "model.pkl")
model = joblib.load(model_path)


@app.post("/score")
def score(data: ClientData):
    features = [data.age, data.income, data.education, data.work, data.car]
    approved = not model.predict([features])[0].item()
    return {"approved": approved}