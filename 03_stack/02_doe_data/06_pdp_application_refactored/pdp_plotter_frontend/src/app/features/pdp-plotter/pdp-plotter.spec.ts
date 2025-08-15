import { ComponentFixture, TestBed } from '@angular/core/testing';

import { PdpPlotter } from './pdp-plotter';

describe('PdpPlotter', () => {
  let component: PdpPlotter;
  let fixture: ComponentFixture<PdpPlotter>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [PdpPlotter]
    })
    .compileComponents();

    fixture = TestBed.createComponent(PdpPlotter);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
