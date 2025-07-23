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
  sliderFeatureData: any;
  private subscription!: Subscription;
  constructor(private dataSharingService: DataSharingService) {}

  ngOnInit(): void {

  }

  ngOnDestroy(): void {
    // Abonnement aufräumen, um Speicherlecks zu vermeiden
    if (this.subscription) {
      this.subscription.unsubscribe();
    }
  }

}
