# Dockerfile mit PyInstaller
FROM continuumio/miniconda3:24.7.1-0

WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends patchelf && rm -rf /var/lib/apt/lists/*

# Environment setup
COPY 02_doe_data/05_p10_doe_gaussian_regression/mini_env.yml /tmp/mini_env.yml
# --mount=type=cache,target=/opt/conda/pkgs \

RUN conda config --set channel_priority strict && \
    conda env create -f /tmp/mini_env.yml && \
    conda install -n gpr_minimal pyinstaller && \
    conda clean -afy

# Kopiere Python Dateien
COPY 02_doe_data/05_p10_doe_gaussian_regression/*.py /workspace/
COPY 04_EKPO_Stack_SimModel/02_transform_ANN_to_GPR/*.py /workspace/

# Kompiliere zu eigenständiger Executable
RUN conda run -n gpr_minimal pyinstaller \
    --onefile \
    --name gpr_training \
    --paths /workspace \
    # plus ggf.: --paths /workspace/01 \
    # Torch/Gaussian Processes
    --collect-all torch \
    --collect-all gpytorch \
    --collect-all linear_operator \
    # ONNX / Runtime
    --collect-all onnx \
    --collect-all onnxruntime \
    # FMU-Tooling
    --collect-all fmpy \
    --collect-all mlfmu \
    --collect-all onnx2fmu \
    # Plot/Assets & Datenpakete
    --collect-data CoolProp \
    --collect-data matplotlib \
    --collect-data certifi \
    --collect-all openpyxl \
    --collect-all xlrd \
    --collect-binaries numpy \
    --collect-binaries scipy \
    --collect-binaries mkl \
    --collect-binaries intel_openmp \
    train_gpr_model_improved.py \
    && mv dist/gpr_training /workspace/ \
    && chmod +x /workspace/gpr_training \
    && rm -rf build dist *.spec __pycache__ \
    && find /workspace -type f -name "*.py" -delete
# Verzeichnisse für Daten
RUN mkdir -p /workspace/data /workspace/results && \
    chmod 755 /workspace/data /workspace/results

ENV PYTHONUNBUFFERED=1


# Direkte Executable als Entrypoint
ENTRYPOINT ["/workspace/gpr_training"]
CMD ["--help"]


