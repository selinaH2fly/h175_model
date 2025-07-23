import { TestBed } from '@angular/core/testing';

import { PdpPlotter } from './pdp-plotter';

describe('PdpPlotter', () => {
  let service: PdpPlotter;

  beforeEach(() => {
    TestBed.configureTestingModule({});
    service = TestBed.inject(PdpPlotter);
  });

  it('should be created', () => {
    expect(service).toBeTruthy();
  });
});
