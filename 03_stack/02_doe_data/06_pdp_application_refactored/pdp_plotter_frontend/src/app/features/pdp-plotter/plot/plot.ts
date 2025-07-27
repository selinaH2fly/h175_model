import { Component, OnInit,OnDestroy } from '@angular/core';
import { DataSharingService } from '../../../shared/data-sharing';
import { Subscription } from 'rxjs';
import { CommonModule } from '@angular/common'; // Importiere CommonModule
import { PlotlyModule } from 'angular-plotly.js';
@Component({
  selector: 'app-plot',
  imports: [CommonModule, PlotlyModule],
  templateUrl: './plot.html',
  styleUrl: './plot.css'
})
export class Plot implements  OnInit, OnDestroy {
  plotData: any;
  private subscription!: Subscription;
  constructor(private dataSharingService: DataSharingService) {}

  ngOnInit(): void {
    // Abonnement auf das Observable, um Slider-Daten zu erhalten
   this.subscription = this.dataSharingService.plotData$.subscribe(data => {
    if (data) {
      this.plotData = this.preparePlotData(data.plot_data);
    } else {
      this.plotData = null; // Optional: Plot-Daten zurücksetzen
    }
  });
  }

  ngOnDestroy(): void {
    // Abonnement aufräumen, um Speicherlecks zu vermeiden
    if (this.subscription) {
      this.subscription.unsubscribe();
    }
  }
private preparePlotData(plotData: any): any {
    // Bereite die Daten für Plotly vor
    plotData.models.forEach((model: any) => {
      model.features.forEach((feature: any) => {
        feature.data = [
          {
            x: feature.grid, // x-Achse (Grid-Werte)
            y: feature.pdp,  // y-Achse (PDP-Werte)
            type: 'scatter',
            mode: 'lines',
            name: feature.feature_name
          }
        ];

        feature.layout = {
          title: `${feature.feature_name} - PDP`,
          xaxis: { title: 'Grid' },
          yaxis: { title: 'PDP' }
        };
      });
    });

    return plotData;
  }
}