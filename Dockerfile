FROM python:3.11.9-slim-bookworm
WORKDIR /app
COPY requirements-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-lock.txt \
    && mkdir runtime && chown 10001:10001 runtime
COPY tower tower
USER 10001:10001
RUN python -m tower.pipeline --source synthetic
ENV TOWER_DATA_DIR=/app/runtime/synthetic
EXPOSE 8100
CMD ["python", "-m", "uvicorn", "tower.api:app", "--host", "0.0.0.0", "--port", "8100"]
