import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

@Injectable({
  providedIn: 'root'
})
export class PdpPlotter {
    private apiUrl = 'http://localhost:8000/api/v1/plotter';
    //private apiUrl = 'http://10.10.71.30:8001/api/v1/plotter';
    constructor(private http: HttpClient) {}
    
    sendFeatureData(data: any): Observable<any> {
      return this.http.post(`${this.apiUrl}/features`, data);
    }

}
