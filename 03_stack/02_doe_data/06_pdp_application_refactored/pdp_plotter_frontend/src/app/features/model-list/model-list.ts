import { Component, OnInit } from '@angular/core';
import { Model } from '../../services/model';
import { AvailableModel } from '../../services/model.interfaces';
import { HttpClient } from '@angular/common/http';
import { NgModule } from '@angular/core';
import { CommonModule } from '@angular/common';
@Component({
  selector: 'app-model-list',
  imports: [CommonModule],
  templateUrl: './model-list.html',
  styleUrl: './model-list.css'
})
export class ModelListComponent implements OnInit {
  availableModels: AvailableModel[] = [];
  selectedModels: AvailableModel[] = [];
  totalCount = 0;

  constructor(private modelService: Model, private http: HttpClient) {}

  ngOnInit(): void {
    this.modelService.getAvailableModels().subscribe({
      next: (response) => {
        console.log('Verfügbare Modelle:', response);
        this.availableModels = response.available_models;
        this.totalCount = response.total_count;
      },
      error: (err) => {
        // Fehlerbehandlung
        console.error('Fehler beim Laden der Modelle:', err);
      }
    });
  }

  isSelected(model: any): boolean {
    return this.selectedModels.includes(model);
  }

  toggleModelSelection(model: any): void {
    if (this.isSelected(model)) {
      this.selectedModels = this.selectedModels.filter(m => m !== model);
    } else {
      this.selectedModels.push(model);
    }
  }
  submitSelectedModels(): void {
    // this.http.post('/api/models/submit-selection', {
    //   selected: this.selectedModels
    // }).subscribe({
    //   next: () => alert('Auswahl erfolgreich gesendet'),
    //   error: err => alert('Fehler beim Senden: ' + err.message)
    // });
  }
  formatFileSize(bytes: number): string {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }
}
