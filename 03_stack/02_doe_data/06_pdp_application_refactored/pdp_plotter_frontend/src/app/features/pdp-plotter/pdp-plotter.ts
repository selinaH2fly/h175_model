import { Component, OnInit } from '@angular/core';
import { FeatureSliderTextbox } from './feature-slider-textbox/feature-slider-textbox';
import { ModelInfo } from './model-info/model-info';
import { Plot } from './plot/plot';
@Component({
  selector: 'app-pdp-plotter',
  templateUrl: './pdp-plotter.html',
  styleUrl: './pdp-plotter.css',
  imports: [FeatureSliderTextbox, ModelInfo, Plot]
})
export class PdpPlotter {
  
}