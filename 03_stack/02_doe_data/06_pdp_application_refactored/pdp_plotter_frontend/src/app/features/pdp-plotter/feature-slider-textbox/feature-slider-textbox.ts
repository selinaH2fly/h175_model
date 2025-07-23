

import { Component, OnInit } from '@angular/core';
import { DataSharingService } from '../../../shared/data-sharing';
import { DecimalPipe } from '@angular/common';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Router } from '@angular/router';
import { PdpPlotter } from '../../../services/pdp-plotter';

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

  constructor(private dataSharingService: DataSharingService, private router: Router, private pdpPlotterService: PdpPlotter) {}

  ngOnInit(): void {
    const modelResponse = this.dataSharingService.getModelResponse();
    this.setSliderValues(modelResponse);  
  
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
  updateFeatureData(feature: string, value: number): void {
    this.sliderValues[feature] = value;
    this.pdpPlotterService.sendFeatureData({ feature_data: { ...this.sliderValues } }).subscribe({
      next: (response) => {
        console.log('Backend-Antwort:', response);
      },
      error: (error) => {
        console.error('Fehler beim Senden der Daten:', error);
      }
    });

    
  }
    goBack(): void {
    this.dataSharingService.setModelResponse(null);
    this.router.navigate(['/']);
  }
}