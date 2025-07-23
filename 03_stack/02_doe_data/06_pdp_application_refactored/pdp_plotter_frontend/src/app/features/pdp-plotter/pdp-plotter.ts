import { Component, OnInit } from '@angular/core';
import { DataSharingService } from '../../shared/data-sharing';
import { DecimalPipe } from '@angular/common';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Router } from '@angular/router';

@Component({
  selector: 'app-pdp-plotter',
  templateUrl: './pdp-plotter.html',
  styleUrl: './pdp-plotter.css',
  imports: [CommonModule, FormsModule, DecimalPipe]
})
export class PdpPlotter implements OnInit {
  featureNames: string[] = [];
  featureRanges: { [key: string]: [number, number] } = {};
  sliderValues: { [key: string]: number } = {};

  constructor(private dataSharingService: DataSharingService, private router: Router) {}

  ngOnInit(): void {
    const response = this.dataSharingService.getModelResponse();
    if (!response || !response.feature_info && !response.joint_feature_ranges) {
      // Optional: Fallback, z.B. zurück zur Model-Liste
      return;
    }
    if (response.joint_feature_ranges){
    this.featureNames = response.results[0].feature_info.feature_names;
    this.featureRanges = response.joint_feature_ranges;
    }
    else{
    this.featureNames = response.feature_info.feature_names;
    this.featureRanges = response.feature_info.feature_ranges;
    }


    // Initialwerte für Slider setzen (z.B. auf Minimum)
    this.featureNames.forEach(feature => {
      this.sliderValues[feature] = this.featureRanges[feature][0];
    });
  }

  getStep(feature: string): number {
    // Optional: Schrittweite dynamisch bestimmen
    const range = this.featureRanges[feature][1] - this.featureRanges[feature][0];
    return range > 10 ? 1 : range > 1 ? 0.1 : 0.01;
  }
    goBack(): void {
    this.dataSharingService.setModelResponse(null);
    this.router.navigate(['/']);
  }
}