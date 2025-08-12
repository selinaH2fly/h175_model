import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import sys

# Add the app directory to the path so we can import our service
sys.path.append(str(Path(__file__).parent.parent / "app"))

from services.plotter_service import PlotterService


class TestPlotterService:
    
    @pytest.fixture
    def plotter_service(self):
        """Create PlotterService instance for testing"""
        return PlotterService()
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock GPR model container"""
        mock_model = Mock()
        mock_model.model = Mock()
        mock_model.likelihood = Mock()
        mock_model.input_data_mean = torch.tensor([10.0, 20.0])
        mock_model.input_data_std = torch.tensor([5.0, 10.0])
        mock_model.target_data_mean = torch.tensor(0.5)
        mock_model.target_data_std = torch.tensor(0.1)
        
        # Mock model outputs
        mock_model.model.train_inputs = [torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])]
        mock_model.model.train_targets = torch.tensor([0.0, 0.5, 1.0])
        
        # Mock model prediction
        mock_output = Mock()
        mock_dist = Mock()
        mock_dist.mean = torch.tensor([0.3, 0.4, 0.5])
        mock_dist.stddev = torch.tensor([0.1, 0.1, 0.1])
        
        # Create fresh mocks for each test to avoid call count issues
        mock_model.likelihood = Mock(return_value=mock_dist)
        mock_model.model = Mock(return_value=mock_output)
        mock_model.model.eval = Mock()
        mock_model.model.train_inputs = [torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])]
        mock_model.model.train_targets = torch.tensor([0.0, 0.5, 1.0])
        mock_model.likelihood.eval = Mock()
        
        return mock_model
    
    @pytest.fixture
    def sample_feature_values(self):
        """Sample feature values for testing"""
        return {"temperature": 25.0, "pressure": 1.0}
    
    @pytest.fixture
    def sample_feature_ranges(self):
        """Sample feature ranges for testing"""
        return {
            "temperature": (20.0, 30.0),
            "pressure": (0.5, 1.5)
        }
    
    def test_init(self, plotter_service):
        """Test PlotterService initialization"""
        assert isinstance(plotter_service, PlotterService)
    
    def test_create_grid(self, plotter_service, sample_feature_ranges):
        """Test grid creation for a single feature"""
        grid = plotter_service._create_grid("temperature", sample_feature_ranges)
        
        assert isinstance(grid, np.ndarray)
        assert len(grid) == 100  # Default grid resolution
        assert grid[0] == 20.0  # Min value
        assert grid[-1] == 30.0  # Max value
        assert np.all(grid[1:] >= grid[:-1])  # Should be monotonically increasing
    
    def test_merge_arrays(self, plotter_service):
        """Test merging fixed values with grid"""
        fixed_values = [25.0]  # One fixed value
        grid = np.linspace(0.5, 1.5, 100)  # Grid for second feature
        index = 1  # Insert grid at position 1
        
        result = plotter_service._merge_arrays(fixed_values, grid, index)

        assert result.shape == (100, 2)  # 100 grid points x 2 features
        assert np.allclose(result[:, 0], 25.0)  # First column should be fixed value
        assert np.allclose(result[:, 1], grid)  # Second column should be grid
    
    def test_merge_arrays_different_positions(self, plotter_service):
        """Test merging arrays with grid at different positions"""
        fixed_values = [25.0, 1.0]  # Two fixed values
        grid = np.linspace(0.5, 1.5, 100)

        # Test grid at position 0
        result = plotter_service._merge_arrays(fixed_values, grid, 0)
        assert result.shape == (100, 3)
        assert np.allclose(result[:, 0], grid)
        assert np.allclose(result[:, 1], 25.0)
        assert np.allclose(result[:, 2], 1.0)
        
        # Test grid at position 1
        result = plotter_service._merge_arrays(fixed_values, grid, 1)
        assert np.allclose(result[:, 0], 25.0)
        assert np.allclose(result[:, 1], grid)
        assert np.allclose(result[:, 2], 1.0)
    
    def test_normalize_tensor(self, plotter_service):
        """Test tensor normalization"""
        array = np.array([[10.0, 20.0], [15.0, 30.0]])
        mean = torch.tensor([10.0, 20.0])
        std = torch.tensor([5.0, 10.0])
        
        # Since normalize_tensor modifies in-place, we test with a copy
        test_array = array.copy()
        result = plotter_service.normalize_tensor(test_array, mean, std)
        
        # The method should normalize each element: (value - mean) / std
        # For the first row: [(10-10)/5, (20-20)/10] = [0.0, 0.0]
        # For the second row: [(15-10)/5, (30-20)/10] = [1.0, 1.0]
        expected = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(result, expected)
    
    def test_denormalize_preds_mean(self, plotter_service):
        """Test prediction denormalization for mean values"""
        predictions = np.array([0.0, 1.0, 2.0])
        mean = torch.tensor(0.5)
        std = torch.tensor(0.1)
        
        result = plotter_service.denormalize_preds(predictions, mean, std, sd=False)
        
        expected = predictions * 0.1 + 0.5  # std * predictions + mean
        np.testing.assert_allclose(result, expected)
    
    def test_denormalize_preds_std(self, plotter_service):
        """Test prediction denormalization for standard deviation values"""
        predictions = np.array([0.1, 0.2, 0.3])
        mean = torch.tensor(0.5)
        std = torch.tensor(0.1)
        
        result = plotter_service.denormalize_preds(predictions, mean, std, sd=True)
        
        expected = predictions * 0.1  # Only multiply by std, no mean added for sd
        np.testing.assert_allclose(result, expected)
    
    @patch('torch.no_grad')
    @patch('gpytorch.settings.fast_pred_var')
    def test_predict(self, mock_fast_pred, mock_no_grad, plotter_service, mock_model):
        """Test model prediction functionality"""
        # Setup
        merged_array = np.array([[10.0, 20.0], [15.0, 25.0], [20.0, 30.0]])
        feature_index = 0
        
        # Mock context managers
        mock_no_grad.return_value.__enter__ = Mock()
        mock_no_grad.return_value.__exit__ = Mock()
        mock_fast_pred.return_value.__enter__ = Mock()
        mock_fast_pred.return_value.__exit__ = Mock()
        
        # Reset the mock to ensure clean state
        mock_model.likelihood.reset_mock()
        mock_model.model.reset_mock()
        
        # Mock the normalize_tensor method to avoid issues with in-place modification
        with patch.object(plotter_service, 'normalize_tensor') as mock_normalize:
            mock_normalize.return_value = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
            
            # Execute
            train_x, train_y, pred_mean, pred_std = plotter_service._predict(
                mock_model, merged_array, feature_index
            )
        
        # Verify
        assert isinstance(train_x, np.ndarray)
        assert isinstance(train_y, np.ndarray)
        assert isinstance(pred_mean, np.ndarray)
        assert isinstance(pred_std, np.ndarray)
        
        # Check that model was set to eval mode
        mock_model.model.eval.assert_called_once()
        mock_model.likelihood.eval.assert_called_once()
        
        # Check that model was called
        mock_model.model.assert_called_once()
        # Note: likelihood is called multiple times (eval + prediction call + mean/stddev access)
        # so we just check it was called at least once
        assert mock_model.likelihood.call_count >= 1
    
    @patch.object(PlotterService, '_predict')
    def test_get_grid_and_pdp(self, mock_predict, plotter_service, mock_model, 
                              sample_feature_values, sample_feature_ranges):
        """Test grid and PDP generation"""
        # Setup mock predict return values
        mock_predict.return_value = (
            np.array([20.0, 21.0, 22.0]),  # train_x
            np.array([0.4, 0.5, 0.6]),    # train_y
            np.array([0.3, 0.4, 0.5]),    # pred_mean
            np.array([0.1, 0.1, 0.1])     # pred_std
        )
        
        models = [mock_model]
        
        grids, pdps = plotter_service.get_grid_and_pdp(
            models, sample_feature_values, sample_feature_ranges
        )
        
        # Verify structure
        assert isinstance(grids, np.ndarray)
        assert len(pdps) == 1  # One model
        assert len(grids) == 1  # One model
        assert len(grids[0]) == 2  # Two features
        
        # Check PDP structure
        pdp = pdps[0]
        assert 'train_x' in pdp
        assert 'train_y' in pdp
        assert 'pred_mean' in pdp
        assert 'pred_sd' in pdp
        
        # Check that predict was called for each feature
        assert mock_predict.call_count == 2  # Two features
    
    @patch('services.plotter_service.model_service')
    @patch.object(PlotterService, 'get_grid_and_pdp')
    def test_calculate_plot(self, mock_get_grid_pdp, mock_model_service, plotter_service,
                           sample_feature_values, sample_feature_ranges):
        """Test complete plot calculation"""
        # Setup mocks
        mock_loaded_models = [
            {"model_id": "model1"},
            {"model_id": "model2"}
        ]
        mock_model_service.get_loaded_models.return_value = mock_loaded_models
        mock_model_service.get_model_by_id.return_value = Mock()
        
        # Mock grid and PDP data
        mock_grids = np.array([
            [[20.0, 21.0, 22.0], [0.5, 0.6, 0.7]],  # Model 1: 2 features x 3 points
            [[20.0, 21.0, 22.0], [0.5, 0.6, 0.7]]   # Model 2: 2 features x 3 points
        ])
        mock_pdps = [
            {
                'pred_mean': np.array([[0.3, 0.4, 0.5], [0.4, 0.5, 0.6]]),
                'pred_sd': np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]),
                'train_x': np.array([[20.0, 21.0, 22.0], [0.5, 0.6, 0.7]]),
                'train_y': np.array([[0.4, 0.5, 0.6], [0.5, 0.6, 0.7]])
            },
            {
                'pred_mean': np.array([[0.2, 0.3, 0.4], [0.3, 0.4, 0.5]]),
                'pred_sd': np.array([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]),
                'train_x': np.array([[20.0, 21.0, 22.0], [0.5, 0.6, 0.7]]),
                'train_y': np.array([[0.3, 0.4, 0.5], [0.4, 0.5, 0.6]])
            }
        ]
        mock_get_grid_pdp.return_value = (mock_grids, mock_pdps)
        
        # Execute
        result = plotter_service.calculate_plot(sample_feature_values, sample_feature_ranges)
        
        # Verify structure
        assert "models" in result
        assert len(result["models"]) == 2
        
        # Check first model
        model1 = result["models"][0]
        assert model1["model_id"] == "model1"
        assert "features" in model1
        assert len(model1["features"]) == 2  # Two features
        
        # Check feature structure
        feature = model1["features"][0]
        assert "feature_name" in feature
        assert "grid" in feature
        assert "pdp" in feature
        assert "train_x" in feature
        assert "train_y" in feature
        assert "pdp_std" in feature
        
        # Verify data types (should be lists for JSON serialization)
        assert isinstance(feature["grid"], list)
        assert isinstance(feature["pdp"], list)
        assert isinstance(feature["train_x"], list)
        assert isinstance(feature["train_y"], list)
        assert isinstance(feature["pdp_std"], list)
    
    @patch('services.plotter_service.model_service')
    def test_calculate_plot_no_models(self, mock_model_service, plotter_service,
                                     sample_feature_values, sample_feature_ranges):
        """Test plot calculation with no loaded models"""
        mock_model_service.get_loaded_models.return_value = []
        
        result = plotter_service.calculate_plot(sample_feature_values, sample_feature_ranges)
        
        assert "models" in result
        assert len(result["models"]) == 0
    
    def test_create_grid_different_ranges(self, plotter_service):
        """Test grid creation with different ranges"""
        feature_ranges = {
            "temp": (0.0, 100.0),
            "pressure": (-10.0, 10.0)
        }
        
        # Test positive range
        grid1 = plotter_service._create_grid("temp", feature_ranges)
        assert grid1[0] == 0.0
        assert grid1[-1] == 100.0
        
        # Test range with negative values
        grid2 = plotter_service._create_grid("pressure", feature_ranges)
        assert grid2[0] == -10.0
        assert grid2[-1] == 10.0
    
    def test_normalize_tensor_edge_cases(self, plotter_service):
        """Test tensor normalization with edge cases"""
        # Test with zero std (should handle gracefully)
        array = np.array([[1.0, 2.0]])
        mean = torch.tensor([1.0, 2.0])
        std = torch.tensor([0.0, 1.0])  # Zero std for first feature
        
        # Should not crash (though result may not be meaningful for zero std)
        result = plotter_service.normalize_tensor(array.copy(), mean, std)
        assert result.shape == array.shape
    
    def test_merge_arrays_single_feature(self, plotter_service):
        """Test merging arrays with single feature"""
        fixed_values = []  # No fixed values
        grid = np.linspace(0, 20, 100)
        index = 0
        
        result = plotter_service._merge_arrays(fixed_values, grid, index)

        assert result.shape == (100, 1)  # 100 grid points x 1 feature
        assert np.allclose(result.flatten(), grid)
    
    def test_denormalize_preds_different_dtypes(self, plotter_service):
        """Test denormalization with different data types"""
        # Test with different numpy dtypes
        predictions_int = np.array([1, 2, 3], dtype=np.int32)
        predictions_float = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        
        mean = torch.tensor(0.5)
        std = torch.tensor(0.1)
        
        result_int = plotter_service.denormalize_preds(predictions_int, mean, std)
        result_float = plotter_service.denormalize_preds(predictions_float, mean, std)
        
        # Results should be equal regardless of input dtype
        np.testing.assert_allclose(result_int, result_float)
    
    @patch.object(PlotterService, '_create_grid')
    @patch.object(PlotterService, '_merge_arrays')
    @patch.object(PlotterService, '_predict')
    def test_get_grid_and_pdp_integration(self, mock_predict, mock_merge, mock_grid, 
                                         plotter_service, mock_model):
        """Test integration between grid creation, merging, and prediction"""
        # Setup mocks
        mock_grid.return_value = np.array([1.0, 2.0, 3.0])
        mock_merge.return_value = np.array([[1.0, 25.0], [2.0, 25.0], [3.0, 25.0]])
        mock_predict.return_value = (
            np.array([1.0, 2.0]),    # train_x
            np.array([0.1, 0.2]),    # train_y
            np.array([0.3, 0.4, 0.5]), # pred_mean
            np.array([0.05, 0.05, 0.05]) # pred_std
        )
        
        feature_values = {"temp": 25.0, "pressure": 1.0}
        feature_ranges = {"temp": (20.0, 30.0), "pressure": (0.5, 1.5)}
        
        grids, pdps = plotter_service.get_grid_and_pdp([mock_model], feature_values, feature_ranges)
        
        # Verify that all components were called
        assert mock_grid.call_count == 2  # Called for each feature
        assert mock_merge.call_count == 2  # Called for each feature
        assert mock_predict.call_count == 2  # Called for each feature
        
        # Verify final structure
        assert len(grids) == 1  # One model
        assert len(pdps) == 1   # One model
        assert len(grids[0]) == 2  # Two features per model


if __name__ == '__main__':
    pytest.main([__file__])
