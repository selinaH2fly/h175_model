import { Component, OnInit,OnDestroy } from '@angular/core';
import { DataSharingService } from '../../../shared/data-sharing';
import { Subscription } from 'rxjs';
@Component({
  selector: 'app-plot',
  imports: [],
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
      this.plotData = data.plot_data;
      console.log('Plot Data:', this.plotData);
    } else {
      console.log('Plot Data wurde zurückgesetzt.');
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

}
