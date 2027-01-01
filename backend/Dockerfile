# Packages are installed before the code is copied, so a code change reuses them.
# They are downloaded again only when a requirements file changes.
FROM python:3.12-slim AS packages
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt

FROM packages AS tests
COPY requirements-dev.txt backend/
RUN pip install --no-cache-dir -r backend/requirements-dev.txt
COPY . backend
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "backend"]

FROM packages AS api
RUN useradd --create-home app && install -d -o app metrics
# The app user owns the code, so that Compose can update it while you work.
COPY --chown=app . backend
USER app
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
