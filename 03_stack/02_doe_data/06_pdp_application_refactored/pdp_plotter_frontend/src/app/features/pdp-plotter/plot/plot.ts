import { Component, OnInit,OnDestroy } from '@angular/core';
import { DataSharingService } from '../../../shared/data-sharing';
import { Subscription, firstValueFrom } from 'rxjs';
import { CommonModule } from '@angular/common'; // Importiere CommonModule
import { PlotlyModule } from 'angular-plotly.js';
@Component({
  selector: 'app-plot',
  imports: [CommonModule, PlotlyModule],
  templateUrl: './plot.html',
  styleUrl: './plot.css'
})
export class Plot implements  OnInit, OnDestroy {
  preparedPlotData: any;
  plotData: any; // Speichert die Plot-Daten
  private subscription!: Subscription;
  private modelVisibility: Map<string, boolean> = new Map(); // Speichere Sichtbarkeitszustand
  showSD: boolean = true;     // Standard Deviation
  showObserved: boolean = false;  // Confidence Interval
  constructor(private dataSharingService: DataSharingService) {}

  ngOnInit(): void {

  const modelResponse = this.dataSharingService.getModelResponse();

  // Abonnement auf das Observable, um auf Änderungen zu reagieren
  this.subscription = this.dataSharingService.plotData$.subscribe(data => {
    if (data && data.plot_data && data.plot_data.models) {
      
      this.plotData = data; // Speichere die Plot-Daten
      console.log('Erhaltene Plot-Daten:', this.plotData);
      this.preparedPlotData = this.preparePlotData(this.plotData.plot_data, this.plotData.feature_data, modelResponse);
    } else {
      console.log('Keine gültigen Plot-Daten erhalten:', data);
      this.preparedPlotData = null; // Optional: Plot-Daten zurücksetzen
    }
  });

  }

  ngOnDestroy(): void {
    // Abonnement aufräumen, um Speicherlecks zu vermeiden
    if (this.subscription) {
      this.subscription.unsubscribe();
    }
  }
 // Toggle Methods
  toggleSD(event: any): void {
    this.showSD = event.target.checked;
    console.log('Show Standard Deviation:', this.showSD);
    console.log(this.preparedPlotData)
    this.refreshPlot(); // Plot neu laden mit neuen Einstellungen
  }

  toggleObserved(event: any): void {
    this.showObserved = event.target.checked;
    console.log('Show Confidence Interval:', this.showObserved);
    this.refreshPlot(); // Plot neu laden mit neuen Einstellungen
  }

  private refreshPlot(): void {
    // Aktualisiere Plot basierend auf Toggle-Zuständen
    if (this.preparedPlotData) {
      //const currentData = this.dataSharingService.getCurrentPlotData();
      const modelResponse = this.dataSharingService.getModelResponse();
      
      if (this.plotData && this.plotData.plot_data) {
        this.preparedPlotData = this.preparePlotData(this.plotData.plot_data, this.plotData.feature_data, modelResponse);
      }
    }
  }
  private getFeatureArray(plotData: any): string[] {
    const firstModel = plotData.models[0];
      if (!firstModel || !firstModel.features || !Array.isArray(firstModel.features)) {
        console.error('Keine Features im ersten Modell gefunden');
        return [];
      }
  
    const featureArray: string[] = firstModel.features.map((feature: any) => feature.feature_name);
    return featureArray
  }

  private createFillArea(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any): any {
      const upper = feature.pdp.map((y: number, i: number) => y + feature.pdp_std[i]);
      const lower = feature.pdp.map((y: number, i: number) => y - feature.pdp_std[i]);

      return {
        x: [...feature.grid, ...feature.grid.slice().reverse()],
        y: [...upper, ...lower.slice().reverse()],
        fill: 'toself',
        fillcolor: color + '33', // transparente Farbe
        line: { width: 0 },
        type: 'scatter',
        mode: 'lines',
        name: `Standard deviation`, 
        showlegend: featureIndex === 0,            // optional: nur bei erstem Feature
        legendgroup: `model_${modelIndex}`,
        visible: isVisible ? true : 'legendonly',
        xaxis: `x${featureIndex + 1}`,
        yaxis: `y${featureIndex + 1}`
      };
    }
  private createLineData(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any): any {
    return   {
        x: feature.grid,
        y: feature.pdp,
        type: 'scatter',
        mode: 'lines',
        name: `${model.model_id}`,
        line: { width: 2, color: color },
        showlegend: featureIndex === 0, // Nur beim ersten Feature Legende zeigen
        legendgroup: `model_${modelIndex}`, // Alle Traces eines Modells gruppieren
        visible: isVisible ? true : 'legendonly', // true oder 'legendonly' // Sichtbarkeit basierend auf dem Zustand
        xaxis: `x${featureIndex + 1}`,
        yaxis: `y${featureIndex + 1}`
            };
    }

  private createPointData(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any, featureName: string): any {
      const currentValue = featureData[featureName];
      const interpolatedY = this.interpolateValue(feature.grid, feature.pdp, currentValue);
      
      if (interpolatedY !== null) {
        const pointData = {
          x: [currentValue],
          y: [interpolatedY],
          type: 'scatter',
          mode: 'markers',
          name: `${model.model_id} - Current`,
          marker: { 
            size: 10, 
            color: color,
            symbol: 'circle',
            line: { width: 2, color: '#ffffff' }
          },
          showlegend: false,
          legendgroup: `model_${modelIndex}`, // Gleiche Gruppe wie die Linie
          visible: isVisible ? true : 'legendonly', // true oder 'legendonly'
          xaxis: `x${featureIndex + 1}`,
          yaxis: `y${featureIndex + 1}`
        };
      return pointData;
    }
    return null;
  }

  private createObservedPoints(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any): any {
    return {
    x: feature.grid,                    // X-Werte aus dem Grid
    y: feature.pdp_observed,           // Y-Werte aus pdp_observed
    type: 'scatter',
    mode: 'markers',                   // Nur Punkte, keine Linie
    name: `${model.model_id} – Observed`,
    marker: {
      size: 6,                         // Kleinere Punkte
      color: '#666666',                
      symbol: 'star',                  
      line: { width: 1, color: '#ffffff' }
    },
    showlegend: featureIndex === 0,    // Nur beim ersten Feature in Legende
    legendgroup: `observed points`, //Eigene Legendengruppe
    visible: isVisible ? true : 'legendonly',
    xaxis: `x${featureIndex + 1}`,
    yaxis: `y${featureIndex + 1}`
  };
  }

  private createLayout(featureArray: string[], targetName: string, rows: number, cols: number, allData: any[]): any {
    return {
      title: {
        text: 'Partial Dependence Plots',
        font: { size: 18 }, 
        y: 0.98, // Titel weiter nach oben
      yanchor: 'top'
      },
      showlegend: true,
      legend: {
        x: 0.5,
        y: 1.02,
        xanchor: 'center',
        yanchor: 'bottom',
        orientation: 'h',
        bgcolor: 'rgba(255, 255, 255, 0.9)',
        bordercolor: 'rgba(0, 0, 0, 0.3)',
        borderwidth: 1,
        font: { size: 11 }
      },
      grid: {
        rows: rows,
        columns: cols,
        pattern: 'independent',
        roworder: 'top to bottom'
      }, 
        autosize: true,
        margin: { l: 80, r: 40, t: 80, b: 60 }, // Minimale Margins
        height: Math.max(600, rows * 300), // Dynamische Höhe basierend auf Anzahl Zeilen
        width: null
    };
  }
  private preparePlotData(plotData: any, featureData: any, modelResponse: any): any {
    if (!plotData || !plotData.models || !Array.isArray(plotData.models)) {
      console.error('Ungültige plotData-Struktur:', plotData);
      return null;
    }
    const featureArray= this.getFeatureArray(plotData);
    
    console.log('Features:', featureArray);
    const numFeatures = featureArray.length;
  
    // Berechne Grid-Layout (2 Spalten)
    const cols = 2;
    const rows = Math.ceil(numFeatures / cols);
    
    // Alle Daten in einem Array sammeln
    const allData: any[] = [];
    
    // Farben für verschiedene Modelle
    const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'];
    const targetName = modelResponse?.model_info?.target_name || 'Target';
    
    

    
// Initialisiere Sichtbarkeit für neue Modelle
    plotData.models.forEach((model: any) => {
      if (!this.modelVisibility.has(model.model_id)) {
        this.modelVisibility.set(model.model_id, true); // Initial sichtbar
      }
    });
    plotData.models.forEach((model: any, modelIndex: number) => {
      const color = colors[modelIndex % colors.length];
      const isVisible = this.modelVisibility.get(model.model_id) ?? true; 
      if (model && model.features && Array.isArray(model.features)) {
        model.features.forEach((feature: any) => {
          if (feature && feature.grid && feature.pdp) {
            const featureName = feature.feature_name;
            const featureIndex = featureArray.indexOf(featureName);
            // draw Standardabweichung
            if (this.showSD && feature.pdp_std && Array.isArray(feature.pdp_std)) {
              const fillArea = this.createFillArea(feature, color, featureIndex, modelIndex, isVisible, allData, model, featureData);
              if (fillArea) {
                allData.push(fillArea);
              } 
            }
            // draw observed
            if (this.showObserved && feature.pdp_observed && Array.isArray(feature.pdp_observed)) {
              const observedPoints = this.createObservedPoints(feature, color, featureIndex, modelIndex, isVisible, allData, model, featureData);
              if (observedPoints) {
                allData.push(observedPoints);
              } 
            }
            // draw mean PDP line
            const lineData = this.createLineData(feature, color, featureIndex, modelIndex, isVisible, allData, model, featureData);
            if (lineData) {
              allData.push(lineData);
            }
            // Draw current Point
            const pointData = this.createPointData(feature, color, featureIndex, modelIndex, isVisible, allData, model, featureData, featureName);
            if (pointData) {
              allData.push(pointData);
            }
          }
        });
      }
    });
      
    // create Layout for subplots
    const layout = this.createLayout(featureArray, targetName, rows, cols, allData);
    
  
   // Achsen für jedes Subplot konfigurieren
    featureArray.forEach((featureName, index) => {
        const axisIndex = index + 1;

        // X-Achse -  Plotly scales automatically
        layout[`xaxis${axisIndex}`] = {
          title: {
            text: featureName,
            font: { size: 12 }
          },
          tickfont: { size: 10 },
          fixedrange: true,
          autorange: true 
        };
      
      // Y-Achse - Synchronisiert und veränderbar
      layout[`yaxis${axisIndex}`] = {
        title: {
          text: targetName,
          font: { size: 12 }
        },
        tickfont: { size: 10 },
        matches: index === 0 ? undefined : 'y',
        fixedrange: false
      };
    });
    return {
      data: allData,
      layout: layout
    };
  }

// Hilfsmethode zur Interpolation des Y-Werts
private interpolateValue(xArray: number[], yArray: number[], targetX: number): number | null {
  if (!xArray || !yArray || xArray.length !== yArray.length) {
    return null;
  }

  // Finde die beiden nächsten Punkte
  for (let i = 0; i < xArray.length - 1; i++) {
    if (targetX >= xArray[i] && targetX <= xArray[i + 1]) {
      // Lineare Interpolation
      const x1 = xArray[i];
      const x2 = xArray[i + 1];
      const y1 = yArray[i];
      const y2 = yArray[i + 1];
      
      const interpolatedY = y1 + ((targetX - x1) / (x2 - x1)) * (y2 - y1);
      return interpolatedY;
    }
  }

  // Falls targetX außerhalb des Bereichs liegt
  if (targetX <= xArray[0]) {
    return yArray[0];
  } else if (targetX >= xArray[xArray.length - 1]) {
    return yArray[yArray.length - 1];
  }

  return null;
}

}