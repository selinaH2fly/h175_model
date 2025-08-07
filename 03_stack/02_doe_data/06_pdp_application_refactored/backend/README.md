# PDP Application Backend

This is the backend service for the Partial Dependence Plot (PDP) application, built with FastAPI. The backend provides REST API endpoints for loading machine learning models (specifically Gaussian Process Regression models) and generating partial dependence plots for feature analysis.

## Architecture Overview

The backend follows a clean architecture pattern with separation of concerns:

```
backend/
├── app/
│   ├── main.py              # FastAPI application entry point
│   ├── api/                 # API layer - REST endpoints
│   └── services/            # Business logic layer
├── tests/                   # Unit tests
├── Dockerfile              # Container configuration
├── requirements.txt        # Python dependencies
└── .dockerignore           # Docker build exclusions
```

## API Directory (`app/api/`)

The API directory contains the REST API endpoints organized by version and functionality:

### `api/v1/models.py`
Handles all model-related operations:
- **GET `/api/v1/models/available`** - Lists all available model files from the trained models directory
- **POST `/api/v1/models/load`** - Loads a single model into memory and returns feature information
- **POST `/api/v1/models/load-multiple`** - Loads multiple models at once with compatibility validation
- **GET `/api/v1/models/loaded`** - Returns all currently loaded models
- **GET `/api/v1/models/features/{model_id}`** - Returns feature information for a specific model
- **POST `/api/v1/models/validate-compatibility`** - Checks if selected models have compatible features
- **DELETE `/api/v1/models/unload`** - Unloads specified models from memory

Key features:
- Automatic feature extraction from model files without full loading
- Model compatibility validation based on feature names
- Memory management with model loading/unloading
- Comprehensive error handling and logging

### `api/v1/plotter.py`
Handles plot generation requests:
- **POST `/api/v1/plotter/features`** - Processes feature data and generates partial dependence plot data

Takes feature values and ranges as input and returns plot data including:
- Grid points for x-axis
- Partial dependence predictions
- Training data points
- Prediction uncertainties (standard deviations)

## Services Directory (`app/services/`)

The services directory contains the business logic and core functionality:

### `model_service.py`
Core service for model management:

**Key Responsibilities:**
- **Model Discovery**: Recursively scans for `.pth` and `.pkl` files in the trained models directory
- **Model Loading**: Uses the GPR (Gaussian Process Regression) framework to load PyTorch-based models
- **Feature Extraction**: Extracts feature names, target names, and normalization parameters from model files
- **Compatibility Validation**: Ensures loaded models have matching feature sets for joint analysis
- **Memory Management**: Tracks loaded models and provides unloading capabilities
- **Path Resolution**: Supports both containerized deployment (via `MODELS_DIRECTORY` env var) and local development

**Key Methods:**
- `get_available_models()`: Returns model files with metadata and feature information
- `load_selected_model()`: Loads a GPR model using the custom GPR framework
- `validate_model_compatibility()`: Checks feature compatibility across multiple models
- `get_model_features()`: Calculates feature ranges from denormalized training data
- `_calculate_joint_feature_ranges()`: Computes overlapping ranges for multiple models

### `plotter_service.py`
Service for generating partial dependence plot data:

**Key Responsibilities:**
- **Grid Generation**: Creates uniform grids across feature ranges for PDP calculation
- **Prediction Generation**: Uses loaded GPR models to predict across feature grids
- **Data Normalization**: Handles input normalization and output denormalization
- **Training Data Extraction**: Provides training data points for overlay on plots
- **Uncertainty Quantification**: Calculates prediction standard deviations

**Key Methods:**
- `calculate_plot()`: Main orchestrator that generates plot data for all loaded models
- `get_grid_and_pdp()`: Generates grids and partial dependence predictions
- `_create_grid()`: Creates linear grids across feature ranges
- `_predict()`: Makes normalized predictions using GPR models
- `normalize_tensor()` / `denormalize_preds()`: Handle data transformations

## Dockerfile

The Dockerfile configures a production-ready container for the backend service:

**What it does:**

1. **Base Image**: Uses `python:3.11-slim` for a lightweight Python environment

2. **Environment Setup**:
   - Sets Python environment variables for optimal container behavior
   - Configures `PYTHONPATH` to include GPR modules
   - Sets `MODELS_DIRECTORY` for model file location in container

3. **System Dependencies**: Installs essential build tools (gcc, g++) for compiling Python packages

4. **Python Dependencies**: Installs all required packages from `requirements.txt` including:
   - FastAPI and Uvicorn for the web framework
   - PyTorch and GPyTorch for machine learning
   - NumPy, SciPy, Pandas for data processing

5. **Application Setup**:
   - Creates a non-root user for security
   - Copies application code to `/code/app`
   - Copies trained models to `/code/models`
   - Copies GPR modules to `/code/gpr`

6. **Security**: Runs the application as a non-root user

7. **Service Configuration**: 
   - Exposes port 8000
   - Starts Uvicorn server with proper proxy headers for load balancer compatibility

**Key Features:**
- Multi-stage approach with dependency caching
- Security-focused with non-root user
- Production-ready with proper environment variables
- Includes all necessary ML dependencies and model files

## Dependencies

### Core Framework
- **FastAPI**: Modern web framework for building APIs
- **Uvicorn**: ASGI server for running FastAPI applications

### Machine Learning
- **PyTorch**: Deep learning framework for model loading
- **GPyTorch**: Gaussian Process library for probabilistic modeling
- **NumPy/SciPy**: Numerical computing libraries

### Data Processing
- **Pandas**: Data manipulation and analysis
- **Joblib**: For model serialization/deserialization

## Usage

The backend is designed to work with Gaussian Process Regression models trained using the custom GPR framework located in the `05_p10_doe_gaussian_regression` directory. It provides a RESTful API for loading these models and generating partial dependence plots for interpretable machine learning analysis.