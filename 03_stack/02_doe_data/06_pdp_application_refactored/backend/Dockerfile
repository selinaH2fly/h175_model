FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/code
# Set models directory environment variable for container
ENV MODELS_DIRECTORY=/code/models

WORKDIR /code

# Install system dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY 02_doe_data/06_pdp_application_refactored/backend/requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /code/requirements.txt


# Create models directory for trained models
RUN mkdir -p /code/models

# Copy application code
COPY 02_doe_data/06_pdp_application_refactored/backend/app /code/app

# Copy trained models from build context
COPY 05_trained_models/ /code/models/

# Create non-root user
RUN useradd --create-home --shell /bin/bash app \
    && chown -R app:app /code
USER app

# Health check - use curl instead of wget and longer start period
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Expose port
EXPOSE 8000

# Start server with uvicorn (more reliable than fastapi CLI)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
