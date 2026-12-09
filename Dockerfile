# Small official Python image
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first: Docker caches this layer, so rebuilding after a
# code change does not reinstall everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as a non-root user (security best practice).
RUN useradd --create-home appuser
COPY --chown=appuser . .
USER appuser

# Build the database and vector store inside the image.
# (This also downloads the small embedding model once, at build time.)
RUN python -m app.ingest

EXPOSE 8000
# The API key is NOT baked into the image: pass it at run time with --env-file .env
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
