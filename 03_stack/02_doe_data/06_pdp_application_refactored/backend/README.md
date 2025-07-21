# FastAPI Backend - PDP Model Comparison Tool

## Übersicht

Diese FastAPI-Anwendung stellt ein Backend für den Vergleich von Partial Dependence Plots (PDP) zwischen mehreren ML-Modellen bereit.

## Projektstruktur

```
backend/
├── app/
│   ├── __init__.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── endpoints/
│   │       ├── __init__.py
│   │       ├── models.py      # Model management endpoints
│   │       └── pdp.py         # PDP calculation endpoints
│   ├── cache/
│   │   ├── __init__.py
│   │   └── cache_manager.py   # Caching system
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py          # Application configuration
│   │   └── exceptions.py      # Custom exceptions
│   ├── models/
│   │   ├── __init__.py
│   │   └── database.py        # Data models and registry
│   ├── schemas/
│   │   └── __init__.py        # Pydantic schemas
│   ├── services/
│   │   ├── __init__.py
│   │   ├── model_service.py   # Model management logic
│   │   └── pdp_service.py     # PDP calculation logic
│   └── utils/
│       ├── __init__.py
│       └── helpers.py         # Utility functions
├── tests/
│   ├── __init__.py
│   └── conftest.py           # Test configuration
├── main.py                   # FastAPI application entry point
├── requirements.txt          # Python dependencies
├── .env.example             # Environment variables template
└── README.md               # This file
```

## Features

### Model Management
- Model Upload (`.pkl`, `.joblib`, `.pt`, `.pth`)
- Model Validation und Metadata Extraction
- Model Listing und Information
- Model Deletion

### PDP Calculations
- Single Model PDP Calculation
- Multi-Model PDP Comparison
- Feature Range Analysis
- Configurable Grid Resolution
- Background Task Processing

### Caching System
- In-Memory Caching mit TTL
- Cache Statistics
- Manual Cache Management
- Performance Optimization

### API Endpoints

#### Models (`/api/v1/models`)
- `POST /upload` - Model hochladen
- `GET /` - Alle Models auflisten
- `GET /{model_id}` - Model Information
- `DELETE /{model_id}` - Model löschen
- `GET /{model_id}/features` - Feature Information
- `GET /{model_id}/validate` - Model validieren

#### PDP (`/api/v1/pdp`)
- `POST /calculate` - PDP für ein Model berechnen
- `POST /compare` - PDP für mehrere Models vergleichen
- `GET /features/{model_id}` - Feature Ranges
- `POST /batch-calculate` - Batch PDP Calculation
- `GET /cache/stats` - Cache Statistiken
- `DELETE /cache/clear` - Cache leeren

## Installation und Setup

### 1. Python Environment

```bash
# Erstelle virtual environment
python -m venv venv

# Aktiviere environment (Windows)
venv\Scripts\activate

# Aktiviere environment (Linux/Mac)
source venv/bin/activate
```

### 2. Dependencies installieren

```bash
pip install -r requirements.txt
```

### 3. Environment Variables

```bash
# Kopiere .env.example zu .env
cp .env.example .env

# Bearbeite .env nach Bedarf
```

### 4. Shared Module Setup

Stelle sicher, dass der Pfad zu `05_p10_doe_gaussian_regression` in der `.env` Datei korrekt gesetzt ist:

```bash
SHARED_MODULE_PATH=../../05_p10_doe_gaussian_regression
```

### 5. Application starten

```bash
# Development server
python main.py

# Oder mit uvicorn
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

## API Dokumentation

Sobald die Anwendung läuft, ist die API-Dokumentation verfügbar unter:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Konfiguration

### Environment Variables

| Variable | Default | Beschreibung |
|----------|---------|-------------|
| `HOST` | 0.0.0.0 | Server Host |
| `PORT` | 8000 | Server Port |
| `DEBUG` | True | Debug Mode |
| `MAX_FILE_SIZE` | 52428800 | Max Upload Größe (50MB) |
| `MAX_MODELS` | 20 | Maximum Anzahl Models |
| `CACHE_TTL` | 3600 | Cache TTL in Sekunden |
| `DEFAULT_GRID_RESOLUTION` | 50 | Standard Grid Resolution |
