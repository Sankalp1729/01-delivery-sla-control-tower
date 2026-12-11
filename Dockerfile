FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && mkdir runtime && chown 10001:10001 runtime
COPY tower tower
USER 10001:10001
RUN python -m tower.pipeline --source synthetic
ENV TOWER_DATA_DIR=/app/runtime/synthetic
EXPOSE 8100
CMD ["python", "-m", "uvicorn", "tower.api:app", "--host", "0.0.0.0", "--port", "8100"]
