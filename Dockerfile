FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 APP_ENV=production ENABLE_DENSE=false
WORKDIR /app
COPY requirements-api.txt .
RUN --mount=type=secret,id=ca,target=/run/secrets/ca.pem sh -c 'if [ -f /run/secrets/ca.pem ]; then export PIP_CERT=/run/secrets/ca.pem; fi; pip install --no-cache-dir --only-binary=:all: -r requirements-api.txt && pip check'
COPY src/ src/
COPY models/ models/
COPY start.py .
RUN chmod -R a+rX src models start.py
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=4s --start-period=30s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/ready',timeout=3)"
CMD ["python", "start.py"]
