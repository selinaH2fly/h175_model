import pytest
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock, Mock
import torch
import numpy as np
from datetime import datetime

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
        service = ModelService()
        service.trained_models_path = temp_dir
        service.models = {}  # Clear any existing models
        return service
    
    def test_init(self):
        """Test ModelService initialization"""
        service = ModelService()
        assert isinstance(service.models, dict)
        assert len(service.models) == 0
        assert isinstance(service.trained_models_path, Path)
    
    @patch.dict(os.environ, {'MODELS_DIRECTORY': '/test/models'})
    def test_get_trained_models_path_environment_variable(self):
        """Test path resolution from environment variable"""
        service = ModelService()
        assert 'test' in str(service.trained_models_path)
    
    def test_get_available_models_empty_directory(self, model_service):
        """Test get_available_models with empty directory"""
        models = model_service.get_available_models()
        assert models == []
    
    def test_get_available_models_nonexistent_directory(self, model_service):
        """Test get_available_models with nonexistent directory"""
        model_service.trained_models_path = Path("/nonexistent/path")
        models = model_service.get_available_models()
        assert models == []
    
    def test_get_available_models_with_files(self, model_service, temp_dir):
        """Test get_available_models with actual model files"""
        # Create test model files
        test_model1 = temp_dir / "model1.pth"
        test_model2 = temp_dir / "subdir" / "model2.pkl"
        test_model2.parent.mkdir(parents=True, exist_ok=True)
        
        # Create dummy files
        test_model1.touch()
        test_model2.touch()
        
        # Create a non-model file that should be ignored
        (temp_dir / "readme.txt").touch()
        
        with patch.object(model_service, '_extract_features_from_file') as mock_extract:
            mock_extract.return_value = {
                "feature_names": ["feature1", "feature2"],
                "target_name": "target",
                "model_type": "RBF",
                "features_available": True,
                "num_features": 2,
                "input_data_mean": [0.0, 0.0],
                "input_data_std": [1.0, 1.0],
                "target_data_mean": 0.0,
                "target_data_std": 1.0
            }
            
            models = model_service.get_available_models()
            
            # Should find 2 model files (.pth and .pkl)
            assert len(models) == 2
            
            # Check that both files are found
            file_names = [model["file_name"] for model in models]
            assert "model1.pth" in file_names
            assert "model2.pkl" in file_names
            
            # Check that features are extracted
            for model in models:
                assert "feature_names" in model
                assert "target_name" in model
                assert model["num_features"] == 2
    
    def test_extract_features_from_file_success(self, model_service):
        """Test successful feature extraction from model file"""
        # Create mock save_dict
        mock_save_dict = {
            'feature_names': ['temp', 'pressure', 'humidity'],
            'target': 'cell_voltage',
            'model_type': 'rbf_ard',
            'input_data_mean': torch.tensor([20.0, 1.0, 0.5]),
            'input_data_std': torch.tensor([5.0, 0.2, 0.1]),
            'target_data_mean': torch.tensor(0.7),
            'target_data_std': torch.tensor(0.1)
        }
        
        with patch('torch.load', return_value=mock_save_dict):
            result = model_service._extract_features_from_file("dummy_path.pth")
            
            assert result["feature_names"] == ['temp', 'pressure', 'humidity']
            assert result["target_name"] == 'cell_voltage'
            assert result["model_type"] == 'rbf_ard'
            assert result["features_available"] == True
            assert result["num_features"] == 3
            assert result["input_data_mean"] == [20.0, 1.0, 0.5]
            # Use approximate comparison for float values
            assert abs(result["target_data_mean"] - 0.7) < 0.001
    
    def test_extract_features_from_file_missing_target(self, model_service):
        """Test feature extraction when target name is missing"""
        mock_save_dict = {
            'feature_names': ['feature1', 'feature2'],
            'model_type': 'rbf'
        }
        
        with patch('torch.load', return_value=mock_save_dict):
            result = model_service._extract_features_from_file("dummy_path.pth")
            
            assert result["target_name"] == "target"  # Default value
    
    def test_extract_features_from_file_error(self, model_service):
        """Test feature extraction with file loading error"""
        with patch('torch.load', side_effect=Exception("File not found")):
            result = model_service._extract_features_from_file("nonexistent.pth")
            
            assert result["feature_names"] == []
            assert result["target_name"] == "Unknown"
            assert result["model_type"] == "Unknown"
            assert result["features_available"] == False
            assert result["num_features"] == 0
    
    @patch('app.services.model_service.load_gpr_model')
    def test_load_selected_model_success(self, mock_load_gpr, model_service):
        """Test successful model loading"""
        # Create mock GPR model container
        mock_container = Mock()
        mock_container.model = Mock()
        mock_container.feature_names = ['temp', 'pressure']
        mock_load_gpr.return_value = mock_container
        
        file_path = "/path/to/model.pth"
        model_id = model_service.load_selected_model(file_path)
        
        # Check that model was loaded and stored
        assert model_id in model_service.models
        assert model_service.models[model_id] == mock_container
        mock_load_gpr.assert_called_once_with(file_path)
    
    
    @patch('app.services.model_service.load_gpr_model')
    def test_load_selected_model_failure(self, mock_load_gpr, model_service):
        """Test model loading failure"""
        mock_load_gpr.side_effect = Exception("Loading failed")
        
        file_path = "/path/to/model.pth"
        
        with pytest.raises(ValueError, match="Failed to load model"):
            model_service.load_selected_model(file_path)
    
    def test_get_model_by_id_existing(self, model_service):
        """Test retrieving an existing model by ID"""
        mock_model = Mock()
        model_id = "test_model"
        model_service.models[model_id] = mock_model
        
        result = model_service.get_model_by_id(model_id)
        assert result == mock_model
    
    def test_get_model_by_id_nonexistent(self, model_service):
        """Test retrieving a nonexistent model by ID"""
        result = model_service.get_model_by_id("nonexistent_model")
        assert result is None
    
    def test_get_loaded_models(self, model_service):
        """Test getting list of loaded models"""
        # Setup test models
        mock_model1 = Mock()
        mock_model1.model = Mock()
        mock_model1.feature_names = ['temp', 'pressure']
        
        mock_model2 = Mock()
        mock_model2.model = Mock()
        mock_model2.feature_names = ['humidity', 'voltage']
        
        model_service.models = {
            "model1": mock_model1,
            "model2": mock_model2
        }
        
        loaded_models = model_service.get_loaded_models()
        
        assert len(loaded_models) == 2
        
        # Check model information
        model_ids = [model["model_id"] for model in loaded_models]
        assert "model1" in model_ids
        assert "model2" in model_ids
        
        for model in loaded_models:
            assert "feature_names" in model
            assert "model_type" in model
            assert "loaded_at" in model
    
    def test_unload_model_existing(self, model_service):
        """Test unloading an existing model"""
        model_id = "test_model"
        model_service.models[model_id] = Mock()
        
        result = model_service.unload_model(model_id)
        
        assert result == True
        assert model_id not in model_service.models
    
    def test_unload_model_nonexistent(self, model_service):
        """Test unloading a nonexistent model"""
        result = model_service.unload_model("nonexistent_model")
        assert result == False
    
    def test_generate_model_id(self, model_service, temp_dir):
        """Test model ID generation from file path"""
        file_path = str(temp_dir / "subdir" / "model_name.pth")
        model_id = model_service._generate_model_id(file_path)
        
        assert "model_name" in model_id
        assert ".pth" not in model_id
    
    def test_generate_model_id_duplicate(self, model_service, temp_dir):
        """Test model ID generation with duplicate handling"""
        file_path = str(temp_dir / "model.pth")
        
        # Generate first ID
        model_id1 = model_service._generate_model_id(file_path)
        model_service.models[model_id1] = Mock()
        
        # Generate second ID for same path - should have timestamp
        model_id2 = model_service._generate_model_id(file_path)
        
        assert model_id1 != model_id2
        assert model_id2.startswith(model_id1.split('_')[0])
    
    def test_validate_model_compatibility_single_model(self, model_service):
        """Test compatibility validation with single model"""
        result = model_service.validate_model_compatibility(["model1"])
        
        assert result["compatible"] == True
        assert "Single model" in result["message"]
    
    def test_validate_model_compatibility_compatible_models(self, model_service):
        """Test compatibility validation with compatible models"""
        # Setup test models with same features
        mock_model1 = Mock()
        mock_model1.feature_names = ['temp', 'pressure', 'humidity']
        
        mock_model2 = Mock()
        mock_model2.feature_names = ['temp', 'pressure', 'humidity']
        
        model_service.models = {
            "model1": mock_model1,
            "model2": mock_model2
        }
        
        result = model_service.validate_model_compatibility(["model1", "model2"])
        
        assert result["compatible"] == True
        assert "compatible features" in result["message"]
    
    def test_validate_model_compatibility_incompatible_models(self, model_service):
        """Test compatibility validation with incompatible models"""
        # Setup test models with different features
        mock_model1 = Mock()
        mock_model1.feature_names = ['temp', 'pressure']
        
        mock_model2 = Mock()
        mock_model2.feature_names = ['temp', 'voltage']  # Different features
        
        model_service.models = {
            "model1": mock_model1,
            "model2": mock_model2
        }
        
        result = model_service.validate_model_compatibility(["model1", "model2"])
        
        assert result["compatible"] == False
        assert "Feature mismatch" in result["message"]
    
    def test_validate_model_compatibility_missing_model(self, model_service):
        """Test compatibility validation with missing model"""
        result = model_service.validate_model_compatibility(["nonexistent_model", "model2"])
        
        assert result["compatible"] == False
        assert "not found" in result["message"]
    
    def test_get_model_features_success(self, model_service):
        """Test getting model features for loaded model"""
        # Setup mock model
        mock_model = Mock()
        mock_model.train_inputs = [torch.tensor([[1.0, 2.0], [3.0, 4.0]])]
        
        mock_container = Mock()
        mock_container.model = mock_model
        mock_container.feature_names = ['temp', 'pressure']
        mock_container.input_data_mean = torch.tensor([0.0, 0.0])
        mock_container.input_data_std = torch.tensor([1.0, 1.0])
        
        model_id = "test_model"
        model_service.models[model_id] = mock_container
        
        with patch.object(model_service, 'denormalize_input') as mock_denorm:
            mock_denorm.return_value = np.array([[1.0, 2.0], [3.0, 4.0]])
            
            result = model_service.get_model_features(model_id)
            
            assert result["model_id"] == model_id
            assert result["feature_names"] == ['temp', 'pressure']
            assert "feature_ranges" in result
            assert "target_name" in result
    
    def test_get_model_features_model_not_loaded(self, model_service):
        """Test getting model features for unloaded model"""
        with pytest.raises(ValueError, match="not loaded"):
            model_service.get_model_features("nonexistent_model")
    
    def test_calculate_feature_ranges(self, model_service):
        """Test calculation of feature ranges from data"""
        # Create test data
        data = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        feature_names = ['temp', 'pressure']
        
        ranges = model_service._calculate_feature_ranges(data, feature_names)
        
        assert ranges['temp'] == (1.0, 3.0)
        assert ranges['pressure'] == (10.0, 30.0)
    
    def test_calculate_feature_ranges_error_handling(self, model_service):
        """Test feature range calculation with malformed data"""
        # Test with incompatible data
        data = "invalid_data"
        feature_names = ['temp', 'pressure']
        
        ranges = model_service._calculate_feature_ranges(data, feature_names)
        
        # Should return default ranges on error
        assert ranges['temp'] == (0.0, 1.0)
        assert ranges['pressure'] == (0.0, 1.0)
    
    def test_calculate_joint_feature_ranges(self, model_service):
        """Test calculation of joint feature ranges for multiple models"""
        # Mock results with feature ranges
        mock_result1 = Mock()
        mock_result1.success = True
        mock_result1.feature_info = {
            "feature_ranges": {"temp": (10.0, 30.0), "pressure": (0.5, 1.5)}
        }
        
        mock_result2 = Mock()
        mock_result2.success = True
        mock_result2.feature_info = {
            "feature_ranges": {"temp": (15.0, 25.0), "pressure": (0.8, 2.0)}
        }
        
        results = [mock_result1, mock_result2]
        joint_ranges = model_service._calculate_joint_feature_ranges(results)
        
        # Should take min of mins and max of maxes
        assert joint_ranges["temp"] == [10.0, 30.0]
        assert joint_ranges["pressure"] == [0.5, 2.0]
    
    def test_calculate_joint_feature_ranges_empty(self, model_service):
        """Test joint feature range calculation with empty results"""
        result = model_service._calculate_joint_feature_ranges([])
        assert result == {}
    
    def test_denormalize_input(self, model_service):
        """Test input denormalization"""
        train_inputs = [torch.tensor([[0.0, 1.0], [2.0, 3.0]])]
        mean = torch.tensor([1.0, 2.0])
        std = torch.tensor([0.5, 1.0])
        
        result = model_service.denormalize_input(train_inputs, mean, std)
        
        # Expected calculation: train_inputs[0] * std + mean
        # [[0.0, 1.0], [2.0, 3.0]] * [0.5, 1.0] + [1.0, 2.0]
        # = [[0.0, 1.0], [1.0, 3.0]] + [1.0, 2.0]
        # = [[1.0, 3.0], [2.0, 5.0]]
        expected = torch.tensor([[1.0, 3.0], [2.0, 5.0]])
        torch.testing.assert_close(result, expected)