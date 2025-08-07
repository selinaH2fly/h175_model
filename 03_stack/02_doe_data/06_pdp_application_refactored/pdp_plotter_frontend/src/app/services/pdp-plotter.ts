import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

@Injectable({
  providedIn: 'root'
})
export class PdpPlotter {
    // private apiUrl = 'http://localhost:8000/api/v1/plotter';  // Use relative URL to go through Nginx proxy
    private apiUrl = '/api/v1/plotter'; 
    constructor(private http: HttpClient) {}
    
    sendFeatureData(data: any): Observable<any> {
      return this.http.post(`${this.apiUrl}/features`, data);
    }

}
