import { Injectable } from '@angular/core';
import { BehaviorSubject } from 'rxjs';

@Injectable({ providedIn: 'root' })
export class DataSharingService {
  private _model_response: any = null;
  private _plot_data: any = null;
  
  private plotDataSubject = new BehaviorSubject<any>({});
  plotData$ = this.plotDataSubject.asObservable();

  setModelResponse(response: any) {
    this._model_response = response;
  }

  getModelResponse() {
    return this._model_response;
  }




  setPlotData(data: any): void {
    this.plotDataSubject.next(data);
  }

  getPlotData(): any {
    return this.plotDataSubject.value;
  }
}