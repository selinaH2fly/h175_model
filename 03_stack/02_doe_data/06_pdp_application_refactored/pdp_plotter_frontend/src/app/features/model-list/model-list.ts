import { Component, OnInit } from '@angular/core';
import { Model } from '../../services/model';
import { AvailableModel } from '../../services/model.interfaces';
import { HttpClient } from '@angular/common/http';
import { CommonModule } from '@angular/common';
import { ToastrService } from 'ngx-toastr';
import { DataSharingService } from '../../shared/data-sharing';
import { Router } from '@angular/router';

@Component({
  selector: 'app-model-list',
  imports: [CommonModule],
  templateUrl: './model-list.html',
  styleUrl: './model-list.css'
})
export class ModelList implements OnInit {
  availableModels: AvailableModel[] = [];
  selectedModels: AvailableModel[] = [];
  totalCount = 0;

  constructor(
    private modelService: Model, 
    private router: Router, 
    private toastr: ToastrService,
    private dataSharingService: DataSharingService
  ) {}

  ngOnInit(): void {
    this.selectedModels = [];
    this.modelService.getAvailableModels().subscribe({
      next: (response) => {
        this.availableModels = response.available_models;
        this.totalCount = response.total_count;
      },
      error: (err) => {
        // Fehlerbehandlung
        this.toastr.error('Error loading models', 'Error');
      }
    });
    this.modelService.getLoadedModels().subscribe({
      next: (response) => { 
        console.log('Loaded models:', response.loaded_models);
        if (response.loaded_models && response.loaded_models.length > 0) {
          this.modelService.unloadModel(response.loaded_models.map(model => model.model_id)).subscribe({
            next: (unloadResponse) => {
              
            },
            error: (err) => {
              this.toastr.error('Error unloading models', 'Error');
            }
          });
        }
      },
      error: (err) => {
        this.toastr.error('Error getting loaded models', 'Error');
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
          this.dataSharingService.setModelResponse(response);
          this.router.navigate(['/pdp-plotter']);
        },
        error: (err) => {
          this.toastr.error('Error loading model', 'Error');
          this.selectedModels = []; // Leeren der Auswahl bei Fehler
        }
      });
      return;
    }
    const filePaths = this.selectedModels.map(model => model.file_path);

    this.modelService.loadMultipleSelectedModel(filePaths).subscribe({
      next: (response) => {
        
        if (response.error_count > 0) {
          this.toastr.error(` ${response?.results?.[0].message} (Model-ID: ${response?.results?.[0].model_info?.model_id ?? 'unbekannt'} und ${response?.results?.[1].model_info?.model_id ?? 'unbekannt'}) `, 'Fehler');
          this.selectedModels = [];
        }
        else{
          this.dataSharingService.setModelResponse(response);
          this.router.navigate(['/pdp-plotter']);
        }

      },
      error: (err) => {
        this.toastr.error('Error loading models', 'Error');
        this.selectedModels = []; // Clear selection on error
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
