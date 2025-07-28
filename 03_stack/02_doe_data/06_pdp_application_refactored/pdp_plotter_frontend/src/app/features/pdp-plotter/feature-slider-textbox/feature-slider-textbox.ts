

import { Component, OnInit } from '@angular/core';
import { DataSharingService } from '../../../shared/data-sharing';
import { DecimalPipe } from '@angular/common';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Router } from '@angular/router';
import { PdpPlotter } from '../../../services/pdp-plotter';
import { Model } from '../../../services/model';
@Component({
  selector: 'app-feature-slider-textbox',
  templateUrl: './feature-slider-textbox.html',
  styleUrl: './feature-slider-textbox.css',
  imports: [CommonModule, FormsModule, DecimalPipe]
})
export class FeatureSliderTextbox implements OnInit {
  featureNames: string[] = [];
  featureRanges: { [key: string]: [number, number] } = {};
  sliderValues: { [key: string]: number } = {};

  constructor(private dataSharingService: DataSharingService, private router: Router, private model: Model, private pdpPlotterService: PdpPlotter) {}

  ngOnInit(): void {
    const modelResponse = this.dataSharingService.getModelResponse();
    this.setSliderValues(modelResponse);  
    this.updateFeatureData()
  
  }
  setSliderValues(modelResponse: any): void {
    if (!modelResponse || !modelResponse.feature_info && !modelResponse.joint_feature_ranges) {
      return;
    }
    this.featureNames = modelResponse.joint_feature_ranges ? modelResponse.results[0].feature_info.feature_names : modelResponse.feature_info.feature_names;
    this.featureRanges = modelResponse.joint_feature_ranges ? modelResponse.joint_feature_ranges : modelResponse.feature_info.feature_ranges;
    // Initialwerte für Slider setzen (z.B. auf Minimum)
    this.featureNames.forEach(feature => {
      const min = this.featureRanges[feature][0];
      const max = this.featureRanges[feature][1];
      this.sliderValues[feature] = parseFloat(((min + max) / 2).toFixed(2));
    });
  }
  getStep(feature: string): number {
    // Optional: Schrittweite dynamisch bestimmen
    const range = this.featureRanges[feature][1] - this.featureRanges[feature][0];
    return range > 10 ? 1 : range > 1 ? 0.1 : 0.01;
  }
  updateFeatureData(feature?: string, value?: number): void {
  // Falls feature und value übergeben wurden, aktualisiere den spezifischen Wert
  if (feature && value !== undefined) {
    this.sliderValues[feature] = value;
  }

  // Erstelle die Request-Daten mit den aktuellen Slider-Werten
  const requestData = {
    feature_data: { ...this.sliderValues },
    feature_ranges: this.featureRanges
  };

  this.pdpPlotterService.sendFeatureData(requestData).subscribe({
    next: (response) => {
      const combinedData = {
        ...response,
        feature_data: { ...this.sliderValues }
      };
      
      this.dataSharingService.setPlotData(combinedData);
    },
    error: (error) => {
      console.error('Fehler beim Senden der Daten:', error);
    }
  });


    
  }

    goBack(): void {
    const modelResponse = this.dataSharingService.getModelResponse();
      if (!modelResponse) {
    console.error('ModelResponse ist null oder undefined.');
    this.router.navigate(['/model-list']); // Navigiere zurück zur Model-Liste
    return;
  }
  const modelIds: string[] = modelResponse.joint_feature_ranges
    ? modelResponse.results.map((result: any) => result.model_id) // Alle model_ids aus results extrahieren
    : [modelResponse?.model_id]
      console.log('Model-ID zum Entladen:', modelIds);
  if (modelIds.length > 0) {
    this.model.unloadModel(modelIds).subscribe({
      next: (response) => {
        console.log('Model erfolgreich entladen:', response.message);
      },
      error: (error) => {
        console.error('Fehler beim Entladen des Modells:', error);
      },
      complete: () => {
        // Navigiere zurück, nachdem das Modell entladen wurde
        this.dataSharingService.setModelResponse(null);
        this.dataSharingService.setPlotData(null);
        this.router.navigate(['/']);
      }
    });
  } else {
    // Falls keine Model-ID vorhanden ist, navigiere direkt zurück
    this.dataSharingService.setModelResponse(null);
    this.dataSharingService.setPlotData(null);
    this.router.navigate(['/']);
  }
  }
}