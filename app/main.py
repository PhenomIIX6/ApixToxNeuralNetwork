from fastapi import FastAPI, Body
from fastapi.responses import FileResponse
from inference import ModelInfernce
import os

model_path = os.getenv("MODEL_PATH", '../train/src/best_model_loss.keras')
scaler_path = os.getenv("SCALER_PATH", '../train/src/scaler.joblib')

app = FastAPI()
model_inference_inst = ModelInfernce(model_path, scaler_path)

@app.get("/")
def root():
    return FileResponse("./index.html")

@app.post("/toxic")
def toxic(data = Body()):
    smiles = data['smiles']
    result = model_inference_inst.predict_from_smile(smiles)
    return result