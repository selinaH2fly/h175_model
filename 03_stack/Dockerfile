# Minimal Dockerfile für GPR Training
FROM continuumio/miniconda3:24.7.1-0

WORKDIR /workspace

# Env zuerst für Cache-Hits (enthält jetzt auch Build-Tools)
COPY 02_doe_data/05_p10_doe_gaussian_regression/mini_env.yml /tmp/mini_env.yml
RUN conda config --set channel_priority strict && \
    conda env create -f /tmp/mini_env.yml && \
    conda clean -afy

# Kopiere die Python Dateien aus dem GPR Verzeichnis
COPY 02_doe_data/05_p10_doe_gaussian_regression/*.py /workspace/

# Kopiere das benötigte 04_EKPO_Stack_SimModel Verzeichnis
COPY 04_EKPO_Stack_SimModel /workspace/04_EKPO_Stack_SimModel/

# Kopiere die Dataset-Dateien
COPY 02_doe_data/01_p10_doe_basic_files /workspace/02_doe_data/01_p10_doe_basic_files/

# Debug: Liste Dateien im Container
RUN ls -la /workspace/
RUN ls -la /workspace/04_EKPO_Stack_SimModel/02_transform_ANN_to_GPR/
RUN echo "=== Dataset Verzeichnis ==="
RUN ls -la /workspace/02_doe_data/01_p10_doe_basic_files/

# Create directories for external data mounting and results
RUN mkdir -p /workspace/data /workspace/results

# Set proper permissions for data directories
RUN chmod 755 /workspace/data /workspace/results

# Set environment variables for container runtime
ENV PYTHONUNBUFFERED=1
ENV APP_DATA_DIR=/workspace/data

# Default entrypoint - can be overridden in docker-compose
ENTRYPOINT ["conda","run","--no-capture-output","-n","gpr_minimal","python","/workspace/train_gpr_model_improved.py"]


