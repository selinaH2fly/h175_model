import { Routes } from '@angular/router';
import { ModelList } from './features/model-list/model-list';
import { PdpPlotter } from './features/pdp-plotter/pdp-plotter';

export const routes: Routes = [
  { path: '', component: ModelList }, // Standard-Route
  { path: 'models', component: ModelList }, // Zusätzliche Route
  { path: 'pdp-plotter', component: PdpPlotter },
  { path: '**', redirectTo: '' } // Fallback für unbekannte Routen
];
