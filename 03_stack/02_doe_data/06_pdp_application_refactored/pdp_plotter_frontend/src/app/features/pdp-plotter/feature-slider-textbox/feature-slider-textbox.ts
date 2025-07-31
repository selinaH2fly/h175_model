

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
    this.featureNames.forEach(feature => {
      const min = this.featureRanges[feature][0];
      const max = this.featureRanges[feature][1];
      this.sliderValues[feature] = parseFloat(((min + max) / 2).toFixed(2));
    });
  }
  getStep(feature: string): number {
    const range = this.featureRanges[feature][1] - this.featureRanges[feature][0];
    return range > 10 ? 1 : range > 1 ? 0.1 : 0.01;
  }
  updateFeatureData(feature?: string, value?: number): void {
  // If feature and value are provided, update the specific value
  if (feature && value !== undefined) {
    this.sliderValues[feature] = value;
  }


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
      console.error('Error when sending feature data:', error);
    }
  });


    
  }

    goBack(): void {
    const modelResponse = this.dataSharingService.getModelResponse();
      if (!modelResponse) {
    console.error('ModelResponse is null or undefined.');
    this.router.navigate(['/model-list']); // Navigate back to the model list
    return;
  }
  const modelIds: string[] = modelResponse.joint_feature_ranges
    ? modelResponse.results.map((result: any) => result.model_id) // Extract all model_ids from results
    : [modelResponse?.model_id]
      console.log('Model-ID zum Entladen:', modelIds);
  if (modelIds.length > 0) {
    this.model.unloadModel(modelIds).subscribe({
      next: (response) => {
      },
      error: (error) => {
        console.error('Error unloading model:', error);
      },
      complete: () => {
        // Navigate back after the model has been unloaded
        this.dataSharingService.setModelResponse(null);
        this.dataSharingService.setPlotData(null);
        this.router.navigate(['/']);
      }
    });
  } else {
    // If no model ID is available, navigate back directly
    this.dataSharingService.setModelResponse(null);
    this.dataSharingService.setPlotData(null);
    this.router.navigate(['/']);
  }
  }
}