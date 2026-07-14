FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
COPY . .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir torch==2.6.0 \
       --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir \
       numpy==2.0.2 pandas==2.2.3 scikit-learn==1.6.1 PyYAML==6.0.2 \
    && python -m pip install --no-cache-dir --no-deps .

CMD ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
