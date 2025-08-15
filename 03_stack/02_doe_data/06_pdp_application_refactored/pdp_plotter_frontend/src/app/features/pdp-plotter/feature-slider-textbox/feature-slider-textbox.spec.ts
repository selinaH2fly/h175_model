import { ComponentFixture, TestBed } from '@angular/core/testing';

import { FeatureSliderTextbox } from './feature-slider-textbox';

describe('FeatureSliderTextbox', () => {
  let component: FeatureSliderTextbox;
  let fixture: ComponentFixture<FeatureSliderTextbox>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FeatureSliderTextbox]
    })
    .compileComponents();

    fixture = TestBed.createComponent(FeatureSliderTextbox);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
