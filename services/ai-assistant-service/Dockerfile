# Build context: repository root (see docker-compose.yml)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 SERVICE_NAME=ai-assistant-service
WORKDIR /app

COPY libs/bank_common /opt/libs/bank_common
COPY services/ai-assistant-service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir /opt/libs/bank_common -r requirements.txt

COPY services/ai-assistant-service/app ./app
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
