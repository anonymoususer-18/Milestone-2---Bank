# Build context: repository root (see docker-compose.yml)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SERVICE_NAME=ai-assistant-service PROMPTS_DIR=/app/prompts TIKTOKEN_CACHE_DIR=/opt/tiktoken
WORKDIR /app

COPY libs/bank_common /opt/libs/bank_common
COPY services/ai-assistant-service/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir /opt/libs/bank_common -r requirements.txt
# pre-download tokenizer files so the container needs no internet access for tokenisation at runtime
RUN python -c "import tiktoken; tiktoken.get_encoding('o200k_base'); tiktoken.get_encoding('cl100k_base')"

COPY prompts ./prompts
COPY services/ai-assistant-service/app ./app
COPY services/ai-assistant-service/tests ./tests
RUN useradd --create-home --uid 10001 appuser && chmod -R a+rX /opt/tiktoken
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=25s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=2).status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
