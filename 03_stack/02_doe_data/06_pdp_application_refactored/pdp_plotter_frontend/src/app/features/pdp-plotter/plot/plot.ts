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
  plotData: any; // Stores the plot data
  private subscription!: Subscription;
  private modelVisibility: Map<string, boolean> = new Map(); // Store visibility state
  private savedAxisRanges: { [key: string]: any } = {}; // Store zoom/pan states
  private savedLegendVisibility: { [key: string]: any } = {}; // Store legend visibility states
  showSD: boolean = true;     // Standard Deviation
  showObserved: boolean = false;  // Observed Data Points
  constructor(private dataSharingService: DataSharingService) {}

  ngOnInit(): void {

  const modelResponse = this.dataSharingService.getModelResponse();

  // Subscribe to the Observable to react to changes
  this.subscription = this.dataSharingService.plotData$.subscribe(data => {
    if (data && data.plot_data && data.plot_data.models) {
      
      // Save current axis ranges before updating with new data
      this.saveAxisRanges();
      
      this.plotData = data; // Store the plot data
      this.preparedPlotData = this.preparePlotData(this.plotData.plot_data, this.plotData.feature_data, modelResponse);
    } else {
      this.preparedPlotData = null; // Optional: reset plot data
    }
  });

  }

  ngOnDestroy(): void {
    // Clean up subscription to avoid memory leaks
    if (this.subscription) {
      this.subscription.unsubscribe();
    }
  }
 // Toggle Methods
  toggleSD(event: any): void {
    this.showSD = event.target.checked;
    this.refreshPlot(); // Reload plot with new settings
  }

  toggleObserved(event: any): void {
    this.showObserved = event.target.checked;
    this.refreshPlot(); // Reload plot with new settings
  }

  private refreshPlot(): void {
    // Save current axis ranges before refreshing
    this.saveAxisRanges();
    
    // Update plot based on toggle states
    if (this.preparedPlotData) {
      //const currentData = this.dataSharingService.getCurrentPlotData();
      const modelResponse = this.dataSharingService.getModelResponse();
      
      if (this.plotData && this.plotData.plot_data) {
        this.preparedPlotData = this.preparePlotData(this.plotData.plot_data, this.plotData.feature_data, modelResponse);
      }
    }
  }

  private saveAxisRanges(): void {
    // Save current axis ranges from the layout
    if (this.preparedPlotData && this.preparedPlotData.layout) {
      Object.keys(this.preparedPlotData.layout).forEach(key => {
        if ((key.startsWith('xaxis') || key.startsWith('yaxis')) && this.preparedPlotData.layout[key].range) {
          this.savedAxisRanges[key] = [...this.preparedPlotData.layout[key].range];
        }
      });
    }
    
    // Save current legend visibility from the plot data
    if (this.preparedPlotData && this.preparedPlotData.data) {
      this.preparedPlotData.data.forEach((trace: any) => {
        if (trace.legendgroup) {
          this.savedLegendVisibility[trace.legendgroup] = trace.visible;
        }
      });
    }
  }
  private getFeatureArray(plotData: any): string[] {
    const firstModel = plotData.models[0];
      if (!firstModel || !firstModel.features || !Array.isArray(firstModel.features)) {
        console.error('No features found in first model');
        return [];
      }
  
    const featureArray: string[] = firstModel.features.map((feature: any) => feature.feature_name);
    return featureArray
  }

  private isCurrentPointOutOfRange(featureName: string, currentValue: number, modelIndex: number, modelResponse: any): boolean {
    if (!modelResponse || !modelResponse.results || !modelResponse.results[modelIndex]) {
      return false;
    }
    
    const modelResult = modelResponse.results[modelIndex];
    if (!modelResult.feature_info || !modelResult.feature_info.feature_ranges || !modelResult.feature_info.feature_ranges[featureName]) {
      return false;
    }
    
    const featureRange = modelResult.feature_info.feature_ranges[featureName];
    const minValue = featureRange[0];
    const maxValue = featureRange[1];
    
    return currentValue < minValue || currentValue > maxValue;
  }

  private getModelColor(baseColor: string, modelIndex: number, featureData: any, modelResponse: any): string {
    // This method is no longer needed since we check per feature
    return baseColor;
  }

  private getFeatureColor(baseColor: string, featureName: string, modelIndex: number, featureData: any, modelResponse: any): string {
    // Check if this specific feature's current value is out of range for this model
    if (!modelResponse || !modelResponse.results || !modelResponse.results[modelIndex]) {
      return baseColor;
    }
    
    const modelResult = modelResponse.results[modelIndex];
    if (!modelResult.feature_info || !modelResult.feature_info.feature_ranges || !modelResult.feature_info.feature_ranges[featureName]) {
      return baseColor;
    }
    
    const currentValue = featureData[featureName];
    if (currentValue === undefined) {
      return baseColor;
    }
    
    if (this.isCurrentPointOutOfRange(featureName, currentValue, modelIndex, modelResponse)) {
      return '#b8b8b8ff'; // Gray color when this feature is out of range
    }
    
    return baseColor; // Original color when this feature is in range
  }

  private createFillArea(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any): any {
      const upper = feature.pdp.map((y: number, i: number) => y + feature.pdp_std[i]);
      const lower = feature.pdp.map((y: number, i: number) => y - feature.pdp_std[i]);

      const legendgroup = `std_deviation_${modelIndex}`;
      const savedVisibility = this.savedLegendVisibility[legendgroup];
      const traceVisible = savedVisibility !== undefined ? savedVisibility : (isVisible ? true : 'legendonly');

      return {
        x: [...feature.grid, ...feature.grid.slice().reverse()],
        y: [...upper, ...lower.slice().reverse()],
        fill: 'toself',
        fillcolor: color + '33', // transparent color
        line: { width: 0 },
        type: 'scatter',
        mode: 'lines',
        name: `${model.model_id} - Standard Deviation`, 
        showlegend: featureIndex === 0,            // only for first feature
        legendgroup: legendgroup,     // Group all std deviations of this model
        visible: traceVisible,
        xaxis: `x${featureIndex + 1}`,
        yaxis: `y${featureIndex + 1}`
      };
    }
  private createLineData(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any): any {
    const legendgroup = `pdp_line_${modelIndex}`;
    const savedVisibility = this.savedLegendVisibility[legendgroup];
    const traceVisible = savedVisibility !== undefined ? savedVisibility : (isVisible ? true : 'legendonly');
    
    return   {
        x: feature.grid,
        y: feature.pdp,
        type: 'scatter',
        mode: 'lines',
        name: `${model.model_id} - PDP Line`,
        line: { width: 2, color: color },
        showlegend: featureIndex === 0, // Only show legend for first feature
        legendgroup: legendgroup, // Group all PDP lines of this model
        visible: traceVisible,
        xaxis: `x${featureIndex + 1}`,
        yaxis: `y${featureIndex + 1}`
            };
    }

  private createPointData(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any, featureName: string): any {
      const currentValue = featureData[featureName];
      const interpolatedY = this.interpolateValue(feature.grid, feature.pdp, currentValue);
      
      if (interpolatedY !== null) {
        const legendgroup = `current_point_${modelIndex}`;
        const savedVisibility = this.savedLegendVisibility[legendgroup];
        const traceVisible = savedVisibility !== undefined ? savedVisibility : (isVisible ? true : 'legendonly');
        
        const pointData = {
          x: [currentValue],
          y: [interpolatedY],
          type: 'scatter',
          mode: 'markers',
          name: `${model.model_id} - Current Point`,
          marker: { 
            size: 10, 
            color: color,
            symbol: 'circle',
            line: { width: 2, color: '#ffffff' }
          },
          showlegend: featureIndex === 0, // Show legend for first feature
          legendgroup: legendgroup, // Group all current points of this model
          visible: traceVisible,
          xaxis: `x${featureIndex + 1}`,
          yaxis: `y${featureIndex + 1}`
        };
      return pointData;
    }
    return null;
  }

  private createObservedPoints(feature: any, color: string, featureIndex: number, modelIndex: number, isVisible: boolean, allData: any[], model: any, featureData: any): any {
    const legendgroup = `observed_data_${modelIndex}`;
    const savedVisibility = this.savedLegendVisibility[legendgroup];
    const traceVisible = savedVisibility !== undefined ? savedVisibility : (isVisible ? true : 'legendonly');
    
    return {
    x: feature.train_x,                    // X-values from training data
    y: feature.train_y,           // Y-values from training data
    type: 'scatter',
    mode: 'markers',                   // Only points, no line
    name: `${model.model_id} - Observed Data`,
    marker: {
      size: 3,                         // Smaller points
      color: color,                
                 
      line: { width: 0.5, color: '#ffffff' }
    },
    showlegend: featureIndex === 0,    // Only show legend for first feature
    legendgroup: legendgroup, // Group all observed data of this model
    visible: traceVisible,
    xaxis: `x${featureIndex + 1}`,
    yaxis: `y${featureIndex + 1}`
  };
  }

  private createFeatureRangeLine(featureName: string, rangeValue: number, rangeType: 'min' | 'max', featureIndex: number, modelIndex: number, color: string, isVisible: boolean): any {
    const legendgroup = `feature_range_${modelIndex}`;
    const savedVisibility = this.savedLegendVisibility[legendgroup];
    const traceVisible = savedVisibility !== undefined ? savedVisibility : (isVisible ? true : 'legendonly');
    
    return {
      x: [rangeValue, rangeValue],  // Vertical line at the range value
                      // From bottom to top of the plot
      type: 'scatter',
      mode: 'lines',
      name: `Feature Range`,
      line: { 
        width: 2, 
        color: color,
        dash: 'dash'              // Dashed line to distinguish from other data
      },
      showlegend: featureIndex === 0 && rangeType === 'min', // Only show legend for first feature and min line
      legendgroup: legendgroup, // Group min and max lines together
      visible: traceVisible,
      xaxis: `x${featureIndex + 1}`,
      yaxis: `y${featureIndex + 1}`
    };
  }

  private createLayout(featureArray: string[], targetName: string, rows: number, cols: number, allData: any[]): any {
    return {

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
        margin: { l: 80, r: 40, t: 80, b: 60 }, // Minimal margins
        height: Math.max(600, rows * 300), // Dynamic height based on number of rows
        width: null
    };
  }
  private preparePlotData(plotData: any, featureData: any, modelResponse: any): any {
    if (!plotData || !plotData.models || !Array.isArray(plotData.models)) {
      console.error('Invalid plotData structure:', plotData);
      return null;
    }
    const featureArray= this.getFeatureArray(plotData);
    
    const numFeatures = featureArray.length;
  
    // Calculate grid layout (2 columns)
    const cols = 2;
    const rows = Math.ceil(numFeatures / cols);
    
    // Collect all data in one array
    const allData: any[] = [];
    
    // Colors for different models
    const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'];
    const targetName = modelResponse?.model_info?.target_name || 'Target';
    
    

    
// Initialize visibility for new models
    plotData.models.forEach((model: any) => {
      if (!this.modelVisibility.has(model.model_id)) {
        this.modelVisibility.set(model.model_id, true); // Initially visible
      }
    });
    plotData.models.forEach((model: any, modelIndex: number) => {
      const baseColor = colors[modelIndex % colors.length];
      const isVisible = this.modelVisibility.get(model.model_id) ?? true; 
      if (model && model.features && Array.isArray(model.features)) {
        model.features.forEach((feature: any) => {
          if (feature && feature.grid && feature.pdp) {
            const featureName = feature.feature_name;
            const featureIndex = featureArray.indexOf(featureName);
            
            // Get color for this specific feature (gray if current point is out of range for this feature)
            const color = this.getFeatureColor(baseColor, featureName, modelIndex, featureData, modelResponse);
            
            // Calculate Y-range for this feature across all models (for feature range lines)
            // const yMin = Math.min(...feature.pdp);
            // const yMax = Math.max(...feature.pdp);
            // const yRange: [number, number] = [yMin, yMax];
            
            // draw standard deviation
            if (this.showSD && feature.pdp_std && Array.isArray(feature.pdp_std)) {
              const fillArea = this.createFillArea(feature, color, featureIndex, modelIndex, isVisible, allData, model, featureData);
              if (fillArea) {
                allData.push(fillArea);
              } 
            }
            // draw observed
            if (this.showObserved && feature.train_x && feature.train_y && Array.isArray(feature.train_x) && Array.isArray(feature.train_y)) {
              const observedPoints = this.createObservedPoints(feature, color, featureIndex, modelIndex, isVisible, allData, model, featureData);
              if (observedPoints) {
                allData.push(observedPoints);
              } 
            }
            
            // Draw feature range lines (min and max) from modelResponse
            if (modelResponse && modelResponse.results && modelResponse.results[modelIndex]) {
              const modelResult = modelResponse.results[modelIndex];
              if (modelResult.feature_info && modelResult.feature_info.feature_ranges && modelResult.feature_info.feature_ranges[featureName]) {
                const featureRange = modelResult.feature_info.feature_ranges[featureName];
                const minValue = featureRange[0];
                const maxValue = featureRange[1];
                
                // Create min line
                const minLine = this.createFeatureRangeLine(featureName, minValue, 'min', featureIndex, modelIndex, color, isVisible);
                allData.push(minLine);
                
                // Create max line
                const maxLine = this.createFeatureRangeLine(featureName, maxValue, 'max', featureIndex, modelIndex, color, isVisible);
                allData.push(maxLine);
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
      
    // create layout for subplots
    const layout = this.createLayout(featureArray, targetName, rows, cols, allData);
    
  
   // Configure axes for each subplot
    featureArray.forEach((featureName, index) => {
        const axisIndex = index + 1;

        // Get the feature range for this feature
        const firstModel = plotData.models[0];
        const feature = firstModel?.features?.find((f: any) => f.feature_name === featureName);
        const grid = feature?.grid;

        // X-Axis - Show first and last values, with automatic intermediate values
        if (grid && grid.length > 1) {
          layout[`xaxis${axisIndex}`] = {
            title: {
              text: featureName,
              font: { size: 12 }
            },
            tickfont: { size: 10 },
            fixedrange: true,
            autorange: true,
            tick0: grid[0],
            dtick: (grid[grid.length - 1] - grid[0]) / 4, // Create ~4 intervals
            showticklabels: true
          };
        } else {
          layout[`xaxis${axisIndex}`] = {
            title: {
              text: featureName,
              font: { size: 12 }
            },
            tickfont: { size: 10 },
            fixedrange: true,
            autorange: true
          };
        }
      
      // Y-Axis - Synchronized and adjustable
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
    
    // Restore saved axis ranges (zoom/pan states)
    this.restoreAxisRanges(layout);
    
    return {
      data: allData,
      layout: layout
    };
  }

  private restoreAxisRanges(layout: any): void {
    // Restore previously saved axis ranges
    Object.keys(this.savedAxisRanges).forEach(key => {
      if (layout[key] && this.savedAxisRanges[key]) {
        layout[key].range = this.savedAxisRanges[key];
        // Disable autorange when we have a saved range
        layout[key].autorange = false;
      }
    });
  }

// Helper method for interpolating Y-values
private interpolateValue(xArray: number[], yArray: number[], targetX: number): number | null {
  if (!xArray || !yArray || xArray.length !== yArray.length) {
    return null;
  }

  // Find the two nearest points
  for (let i = 0; i < xArray.length - 1; i++) {
    if (targetX >= xArray[i] && targetX <= xArray[i + 1]) {
      // Linear interpolation
      const x1 = xArray[i];
      const x2 = xArray[i + 1];
      const y1 = yArray[i];
      const y2 = yArray[i + 1];
      
      const interpolatedY = y1 + ((targetX - x1) / (x2 - x1)) * (y2 - y1);
      return interpolatedY;
    }
  }

  // If targetX is outside the range
  if (targetX <= xArray[0]) {
    return yArray[0];
  } else if (targetX >= xArray[xArray.length - 1]) {
    return yArray[yArray.length - 1];
  }

  return null;
}

}