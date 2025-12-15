FROM python:3.13-slim

WORKDIR /app

# install dependencies first for better layer caching
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY .env.example .

RUN mkdir -p output cache logs

# default environment variables (can be overridden at runtime)
ENV OUTPUT_DIR=/app/output
ENV CACHE_DIR=/app/cache
ENV LOG_DIR=/app/logs
ENV LOG_LEVEL=INFO

ENTRYPOINT ["python", "-m", "src.main"]
CMD ["--help"]
