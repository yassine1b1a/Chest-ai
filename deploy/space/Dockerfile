FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# Hugging Face Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt \
 && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user app ./app
COPY --chown=user models ./models
USER user

# Secrets (set in the Space settings, never in this file): CHEST_API_KEY, and optionally CHEST_MEDGEMMA_URL / CHEST_MEDGEMMA_TOKEN
ENV CHEST_MODELS_DIR=/home/user/app/models \
    CHEST_TORCH_THREADS=2 \
    CHEST_CORS_ORIGINS= \
    CHEST_RATE_LIMIT_PER_MIN=60

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 7860 --proxy-headers --forwarded-allow-ips='*'"]
