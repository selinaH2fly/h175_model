import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

@Injectable({
  providedIn: 'root'
})
export class PdpPlotter {
    private apiUrl = '/api/v1/plotter';  // Use relative URL to go through Nginx proxy
    constructor(private http: HttpClient) {}
    
    sendFeatureData(data: any): Observable<any> {
      return this.http.post(`${this.apiUrl}/features`, data);
    }

}
