
FROM python:3.12-slim

WORKDIR /app

# Install CPU-only PyTorch and Torchvision
RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Install backend dependencies
COPY backend/requirements.txt /app/backend/requirements.txt

RUN pip install --no-cache-dir -r backend/requirements.txt

# Copy backend and model code
COPY backend/ /app/backend/
COPY src/ /app/src/
COPY configs/ /app/configs/

# Copy the selected BatchNorm model
COPY models/checkpoints/traffic_sign_cnn_batchnorm.pth /app/models/checkpoints/traffic_sign_cnn_batchnorm.pth

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
