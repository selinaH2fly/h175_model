import pytest
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock
import torch

# Import your model service
from app.services.model_service import ModelService

class TestModelService:
    
    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing"""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def model_service(self, temp_dir):
        """Create ModelService with temp directory"""
        with patch.dict(os.environ, {'MODELS_DIRECTORY': str(temp_dir)}):
            return ModelService()
    
  