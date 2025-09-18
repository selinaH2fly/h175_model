export interface AvailableModel {
  file_path: string;
  relative_path: string;
  file_name: string;
  file_extension: string;
  file_size: number;
  // Feature-Informationen:
  feature_names: string[];
  target_name: string;
  model_type: string;
  features_available: boolean;
  num_features: number;
  input_data_mean?: number[];
  input_data_std?: number[];
  target_data_mean?: number;
  target_data_std?: number;
}

export interface FeatureInfo {
  model_id: string;
  feature_names: string[];
  feature_ranges: { [key: string]: [number, number] };
  target_name: string;
  train_input_mean: number[];
  train_input_std: number[];
}

export interface LoadModelResponse {
  success: boolean;
  model_id: string;
  message: string;
  model_info: any;
  feature_info: FeatureInfo;
}
export interface LoadMultipleModelsResponse {
  results: LoadModelResponse[];
  success_count: number;
  error_count: number;
  total_count: number;
  message: string;
}