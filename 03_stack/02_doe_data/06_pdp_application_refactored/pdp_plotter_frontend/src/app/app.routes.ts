import { Routes } from '@angular/router';
import { ModelListComponent } from './features/model-list/model-list';

export const routes: Routes = [
  { path: '', component: ModelListComponent }, // Standard-Route
  { path: 'models', component: ModelListComponent }, // Zusätzliche Route
  { path: '**', redirectTo: '' } // Fallback für unbekannte Routen
];
