import { Injectable } from '@angular/core';

@Injectable({ providedIn: 'root' })
export class DataSharingService {
  private _model_response: any = null;

  setModelResponse(response: any) {
    this._model_response = response;
  }

  getModelResponse() {
    return this._model_response;
  }
}