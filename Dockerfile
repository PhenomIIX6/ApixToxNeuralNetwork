FROM python:3.12.3-slim
COPY requirements.txt . 
RUN pip install -r requirements.txt

WORKDIR /home/app
COPY ./app/ .

ENV SCALER_PATH='/mount/scaler.joblib'
ENV MODEL_PATH='/mount/best_model_loss.keras'

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]