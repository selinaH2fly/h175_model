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
RUN apt-get update && \
    apt-get install -y \
    cmake \
    build-essential 

# Kopiere Python Dateien
COPY 02_doe_data/05_p10_doe_gaussian_regression/*.py /workspace/
COPY 04_EKPO_Stack_SimModel/02_transform_ANN_to_GPR/*.py /workspace/
RUN conda run -n gpr_minimal pip install onnx2fmu
RUN ln -s /opt/conda/envs/gpr_minimal/bin/onnx2fmu /usr/local/bin/onnx2fmu || true
RUN conda run -n gpr_minimal pyinstaller \
    --onefile \
    --name gpr_training \
    --paths /workspace \
    --collect-all torch \
    --collect-all gpytorch \
    --collect-all linear_operator \
    --collect-all onnx \
    --collect-all onnxruntime \
    --collect-all fmpy \
    --collect-all mlfmu \
    --collect-all onnx2fmu \
    --collect-data CoolProp \
    --collect-data matplotlib \
    --collect-data certifi \
    --collect-all openpyxl \
    --collect-all xlrd \
    --collect-binaries numpy \
    --collect-binaries scipy \
    --collect-binaries mkl \
    --collect-binaries intel_openmp \
    --hidden-import=mkl \
    --hidden-import=mkl_service \
    --hidden-import=intel_openmp \
    train_gpr_model_improved.py \
    && mv dist/gpr_training /workspace/ \
    && chmod +x /workspace/gpr_training \
    && rm -rf build dist *.spec __pycache__ \
    && find /workspace -type f -name "*.py" -delete

# Symlinks für MKL-Bibliotheken
RUN ln -s /opt/conda/envs/gpr_minimal/lib/libmkl_avx2.so.2 /usr/lib/libmkl_avx2.so.2 || true
RUN ln -s /opt/conda/envs/gpr_minimal/lib/libmkl_def.so.2 /usr/lib/libmkl_def.so.2 || true
# Verzeichnisse für Daten
RUN mkdir -p /workspace/data /workspace/results && \
    chmod 755 /workspace/data /workspace/results

ENV PYTHONUNBUFFERED=1

ENV CONDA_PREFIX=/opt/conda/envs/gpr_minimal
ENV LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
# Direkte Executable als Entrypoint
ENTRYPOINT ["/workspace/gpr_training"]
CMD ["--help"]


