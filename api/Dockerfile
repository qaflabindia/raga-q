FROM python:3.12-slim
WORKDIR /app
ARG WITH_QUANTUM_SDKS=true
COPY requirements.txt requirements-quantum.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_QUANTUM_SDKS" = "true" ]; then pip install --no-cache-dir -r requirements-quantum.txt; fi
COPY app ./app
COPY schema.sql .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
