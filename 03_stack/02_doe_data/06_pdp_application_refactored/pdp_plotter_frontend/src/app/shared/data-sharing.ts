import { Injectable } from '@angular/core';
import { BehaviorSubject } from 'rxjs';

@Injectable({ providedIn: 'root' })
export class DataSharingService {
  private _model_response: any = null;
  private _plot_data: any = null;


  setModelResponse(response: any) {
    this._model_response = response;
  }

  getModelResponse() {
    return this._model_response;
  }
  setPlotData(data: any) {
    this._plot_data = data;
  }
  getPlotData() {
    return this._plot_data;
  }


}