import { Injectable } from '@angular/core';
import { AvailableModel, FeatureInfo, LoadModelResponse, LoadMultipleModelsResponse } from './model.interfaces';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
@Injectable({
  providedIn: 'root'
})
export class Model {
  private apiUrl = 'http://localhost:8000/api/v1/models';  // Use relative URL to go through Nginx proxy
  ///private apiUrl = '/api/v1/models';
  constructor(private http: HttpClient) {}

  getAvailableModels(): Observable<{ available_models: AvailableModel[], total_count: number }> {
    return this.http.get<{ available_models: AvailableModel[], total_count: number }>(`${this.apiUrl}/available`);
  }

  loadSelectedModel(filePath: string): Observable<LoadModelResponse> {
    return this.http.post<LoadModelResponse>(`${this.apiUrl}/load`, { file_path: filePath });
  }
  loadMultipleSelectedModel(filePaths: string[]): Observable<LoadMultipleModelsResponse> {
    return this.http.post<LoadMultipleModelsResponse>(`${this.apiUrl}/load-multiple`, 
      { file_paths: filePaths }
    );
  }
  getLoadedModels(): Observable<{ loaded_models: any[], total_count: number }> {
    return this.http.get<{ loaded_models: any[], total_count: number }>(`${this.apiUrl}/loaded`);
  }

  getModelFeatures(modelId: string): Observable<FeatureInfo> {
    return this.http.get<FeatureInfo>(`${this.apiUrl}/features/${modelId}`);
  }

  validateModelCompatibility(modelIds: string[]): Observable<{ compatible: boolean, message: string }> {
    return this.http.post<{ compatible: boolean, message: string }>(
      `${this.apiUrl}/validate-compatibility`,
      { model_ids: modelIds }
    );
  }

  unloadModel(modelIds: string[]): Observable<{ success: boolean, message: string }> {
    return this.http.delete<{ success: boolean, message: string }>(`${this.apiUrl}/unload`, { body: { model_ids: modelIds } });
  }
}
