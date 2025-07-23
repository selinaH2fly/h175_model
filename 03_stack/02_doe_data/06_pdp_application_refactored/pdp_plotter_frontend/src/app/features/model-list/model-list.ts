import { Component, OnInit } from '@angular/core';
import { Model } from '../../services/model';
import { AvailableModel } from '../../services/model.interfaces';
import { HttpClient } from '@angular/common/http';
import { CommonModule } from '@angular/common';
import { ToastrService } from 'ngx-toastr';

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

  constructor(private modelService: Model, private http: HttpClient, private toastr: ToastrService) {}

  ngOnInit(): void {
    this.modelService.getAvailableModels().subscribe({
      next: (response) => {
        console.log('Verfügbare Modelle:', response);
        this.availableModels = response.available_models;
        this.totalCount = response.total_count;
      },
      error: (err) => {
        // Fehlerbehandlung
        this.toastr.error('Fehler beim Laden der Modelle', 'Fehler');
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
    if (this.selectedModels.length === 0) return;
    if (this.selectedModels.length === 1) {
      const filePath = this.selectedModels[0].file_path;
      this.modelService.loadSelectedModel(filePath).subscribe({
        next: (response) => {
          console.log('Model erfolgreich geladen:', response);
          // Weiterleitung zur PDP-Komponente
        },
        error: (err) => {
          this.toastr.error('Fehler beim Laden des Models', 'Fehler');
          this.selectedModels = []; // Leeren der Auswahl bei Fehler
        }
      });
      return;
    }
    const filePaths = this.selectedModels.map(model => model.file_path);

    this.modelService.loadMultipleSelectedModel(filePaths).subscribe({
      next: (response) => {
        console.log(`${response.success_count} Models erfolgreich geladen`);
        console.log(`${response.error_count} Fehler beim Laden`);
        // Weiterleitung zur PDP-Komponente
      },
      error: (err) => {
        this.toastr.error('Fehler beim Laden der Modelle', 'Fehler');
        this.selectedModels = []; // Leeren der Auswahl bei Fehler
      }
    });
  }
  formatFileSize(bytes: number): string {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }
}
