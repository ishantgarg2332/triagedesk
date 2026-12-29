FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data ./data
COPY src ./src
ENV PYTHONPATH=/app/src MLFLOW_DISABLE_TELEMETRY=true
CMD ["uvicorn", "triagedesk.api:app", "--host", "0.0.0.0", "--port", "8000"]
