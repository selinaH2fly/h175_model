import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { environment } from '../../environments/environment';

@Injectable({
  providedIn: 'root'
})
export class PdpPlotter {
    private apiUrl = `${environment.apiBaseUrl}/plotter`;
    
    constructor(private http: HttpClient) {}
    
    sendFeatureData(data: any): Observable<any> {
      return this.http.post(`${this.apiUrl}/features`, data);
    }

}
