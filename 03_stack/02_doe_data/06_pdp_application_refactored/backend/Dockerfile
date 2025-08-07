FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/code:/code/gpr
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

# Create non-root user FIRST
RUN useradd --create-home --shell /bin/bash app

# Copy application code
COPY 02_doe_data/06_pdp_application_refactored/backend/app /code/app

# Copy trained models from build context (correct path)
COPY 05_trained_models/ /code/models/

# Copy GPR module
COPY 02_doe_data/05_p10_doe_gaussian_regression/ /code/gpr/

# Fix ownership for all copied files
RUN chown -R app:app /code
USER app

# Expose port
EXPOSE 8000

# Start server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]