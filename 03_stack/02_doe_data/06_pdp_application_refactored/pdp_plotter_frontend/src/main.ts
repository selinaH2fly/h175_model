import { bootstrapApplication } from '@angular/platform-browser';
import { appConfig } from './app/app.config';
import { App } from './app/app';

import { PlotlyModule } from 'angular-plotly.js';
import * as PlotlyJS from 'plotly.js-dist-min';

// Use forRoot to provide PlotlyJS
PlotlyModule.forRoot(PlotlyJS);

bootstrapApplication(App, appConfig)
  .catch((err) => console.error(err));
