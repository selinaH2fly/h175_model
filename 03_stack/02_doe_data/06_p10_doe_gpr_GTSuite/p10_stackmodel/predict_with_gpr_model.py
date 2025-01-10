import os
import numpy as np
import torch
import gpytorch



def predict_with_gpr_model(gpr_model_container, input_values):
    # Normalize input values
   # normalized_input = normalize_input(input_values, gpr_model_container.input_data_mean, gpr_model_container.input_data_std)
    
    # Convert to tensor
    input_tensor = torch.tensor(input_values, dtype=torch.float32)
    
    # # normalize the tensor
    # input_tensor_mean = input_tensor.mean()
    # input_tensor_std = input_tensor.std()
    # input_tensor_normalized = (input_tensor - input_tensor_mean) / input_tensor_std

    # Ensure model is in evaluation mode
    gpr_model_container.model.eval()
    gpr_model_container.likelihood.eval()
    
    # Perform prediction
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        # pred_dist = gpr_model_container.likelihood(gpr_model_container.model(input_tensor_normalized))
        pred_dist = gpr_model_container.likelihood(gpr_model_container.model(input_tensor))
    # convert the output tensor to munpy for reverse normalization
    mean_prediction_tensor = pred_dist.mean
    mean_prediction_numpy = mean_prediction_tensor.numpy()
    # ensure gpr_model_container.target_data_std and target_data_mean are numpy arrays
    target_data_std = gpr_model_container.target_data_std.numpy() if isinstance(gpr_model_container.target_data_std, torch.Tensor) else gpr_model_container.target_data_std
    target_data_mean = gpr_model_container.target_data_mean.numpy() if isinstance(gpr_model_container.target_data_mean, torch.Tensor) else gpr_model_container.target_data_mean

    # reverse normalization
    mean_prediction = mean_prediction_numpy * target_data_std + target_data_mean
    # # Reverse normalization for the output
    # mean_prediction = pred_dist.mean.numpy() * gpr_model_container.target_data_std + gpr_model_container.target_data_mean
    # lower, upper = pred_dist.confidence_region()
    # lower = lower.numpy() * gpr_model_container.target_data_std + gpr_model_container.target_data_mean
    # upper = upper.numpy() * gpr_model_container.target_data_std + gpr_model_container.target_data_mean
    
    return mean_prediction#, lower, upper