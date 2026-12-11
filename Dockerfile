FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU wheels of torch keep the image around 1 GB instead of 5+
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps facenet-pytorch

COPY faceattend faceattend
COPY configs configs
COPY scripts scripts

# pretrained FaceNet weights are downloaded into the torch cache on first use
ENV TORCH_HOME=/app/weights/torch
VOLUME ["/app/data", "/app/weights"]
EXPOSE 8000
CMD ["python", "-m", "faceattend", "serve"]
