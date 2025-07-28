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
  plotData: any;
  private subscription!: Subscription;
  constructor(private dataSharingService: DataSharingService) {}

  ngOnInit(): void {

  const modelResponse = this.dataSharingService.getModelResponse();

  // Abonnement auf das Observable, um auf Änderungen zu reagieren
  this.subscription = this.dataSharingService.plotData$.subscribe(data => {
    if (data && data.plot_data && data.plot_data.models) {
      console.log('Erhaltene Plot-Daten:', data);
      this.plotData = this.preparePlotData(data.plot_data, data.feature_data, modelResponse);
    } else {
      console.log('Keine gültigen Plot-Daten erhalten:', data);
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


  private preparePlotData(plotData: any, featureData: any, modelResponse: any): any {
  if (!plotData || !plotData.models || !Array.isArray(plotData.models)) {
    console.error('Ungültige plotData-Struktur:', plotData);
    return null;
  }
  
  const targetName = modelResponse?.model_info?.target_name || 'Target';
  
  // Sammle alle Features
  const features = new Set<string>();
  plotData.models.forEach((model: any) => {
    if (model && model.features && Array.isArray(model.features)) {
      model.features.forEach((feature: any) => {
        if (feature && feature.feature_name) {
          features.add(feature.feature_name);
        }
      });
    }
  });
  
  const featureArray = Array.from(features);
  const numFeatures = featureArray.length;
  
  // Berechne Grid-Layout (2 Spalten)
  const cols = 2;
  const rows = Math.ceil(numFeatures / cols);
  
  // Alle Daten in einem Array sammeln
  const allData: any[] = [];
  
  // Farben für verschiedene Modelle
  const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'];
  const featureRanges = new Map<string, {min: number, max: number}>();

plotData.models.forEach((model: any) => {
  if (model && model.features && Array.isArray(model.features)) {
    model.features.forEach((feature: any) => {
      if (feature && feature.grid && feature.feature_name) {
        const featureName = feature.feature_name;
        const min = Math.min(...feature.grid);
        const max = Math.max(...feature.grid);
        
        if (!featureRanges.has(featureName)) {
          featureRanges.set(featureName, {min, max});
        } else {
          const existing = featureRanges.get(featureName)!;
          featureRanges.set(featureName, {
            min: Math.min(existing.min, min),
            max: Math.max(existing.max, max)
          });
        }
      }
    });
  }
});

  plotData.models.forEach((model: any, modelIndex: number) => {
    const color = colors[modelIndex % colors.length];
    
    if (model && model.features && Array.isArray(model.features)) {
      model.features.forEach((feature: any) => {
        if (feature && feature.grid && feature.pdp) {
          const featureName = feature.feature_name;
          const featureIndex = featureArray.indexOf(featureName);
          
          // Berechne Subplot-Position
          const row = Math.floor(featureIndex / cols) + 1;
          const col = (featureIndex % cols) + 1;
          
          // PDP-Linie
          const lineData = {
            x: feature.grid,
            y: feature.pdp,
            type: 'scatter',
            mode: 'lines',
            name: `${model.model_id}`,
            line: { width: 2, color: color },
            showlegend: featureIndex === 0, // Nur beim ersten Feature Legende zeigen
            xaxis: `x${featureIndex + 1}`,
            yaxis: `y${featureIndex + 1}`
          };
          
          allData.push(lineData);
          
          // Aktueller Punkt
          if (featureData && featureData[featureName] !== undefined) {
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
                xaxis: `x${featureIndex + 1}`,
                yaxis: `y${featureIndex + 1}`
              };
              
              allData.push(pointData);
            }
          }
        }
      });
    }
  });
  
  // Layout für Subplots erstellen
  const layout: any = {
    title: {
      text: 'Partial Dependence Plots',
      font: { size: 18 }, 
      y: 0, // Titel weiter nach oben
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
  
  // Achsen für jedes Subplot konfigurieren
  featureArray.forEach((featureName, index) => {
  const axisIndex = index + 1;
  const range = featureRanges.get(featureName);
  
  // X-Achse - FEST, nicht veränderbar
  layout[`xaxis${axisIndex}`] = {
    title: {
      text: featureName,
      font: { size: 12 }
    },
    tickfont: { size: 10 },
    // Fester Bereich für X-Achse
    range: range ? [range.min * 0.95, range.max * 1.05] : undefined,
    fixedrange: true, // Verhindert Zoomen/Pan auf X-Achse
    autorange: false  // Deaktiviert automatische Bereichsanpassung
  };
  
  // Y-Achse - Synchronisiert und veränderbar
  layout[`yaxis${axisIndex}`] = {
    title: {
      text: targetName,
      font: { size: 12 }
    },
    tickfont: { size: 10 },
    // Synchronisiere alle Y-Achsen mit der ersten
    matches: index === 0 ? undefined : 'y',
    scaleanchor: index === 0 ? undefined : 'y',
    // Y-Achse bleibt zoombar/panbar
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