# Model check Stage D: AL ignition loop

360 records. PN = mean of all 686 AL projection neurons (Hz per cell). 'late' = 500–1000 ms after drive onset; 'persists' = late PN > 20 Hz after the input stopped.

| intervention | 0 Hz: DM1 100 ms pulse → PN early / late | 1 Hz steady PN | 1 Hz, background switched off → PN late | 6 Hz steady PN | 6 Hz off → PN late | 1 Hz steady: exc LN / inh LN / KC / PPL1 | 1 Hz brain-wide spikes |
|---|---|---|---|---|---|---|---|
| intact | 63.2 / 77.0 | 78.5 | 77.2 | 83.4 | 76.9 | 135.6 / 91.1 / 6.4 / 93.3 | 602807 |
| cut_AL_to_outside | 72.9 / 90.0 | 90.8 | 90.0 | 94.6 | 90.0 | 136.0 / 93.0 / 0.0 / 0.0 | 108372 |
| cut_ORN_to_LN | 62.7 / 76.9 | 78.1 | 77.0 | 83.4 | 77.0 | 134.6 / 90.3 / 6.1 / 91.5 | 603639 |
| cut_ORN_to_PN | 0.0 / 0.0 | 77.3 | 77.0 | 16.3 | 61.9 | 135.5 / 90.8 / 5.7 / 89.0 | 588196 |
| cut_PN_to_LN | 1.0 / 0.0 | 1.2 | 1.0 | 4.6 | 16.4 | 0.0 / 0.5 / 0.0 / 0.0 | 2173 |
| cut_excLN_to_LN | 51.9 / 87.5 | 87.9 | 70.0 | 90.0 | 87.5 | 110.6 / 62.7 / 11.2 / 108.8 | 648374 |
| cut_excLN_to_PN | 0.2 / 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 75.4 / 37.0 / 0.0 / 0.0 | 20070 |
| cut_inhLN_to_LN | 66.3 / 80.5 | 81.6 | 80.6 | 86.1 | 80.5 | 158.4 / 110.8 / 7.7 / 98.4 | 620171 |
| cut_inhLN_to_PN | 94.1 / 115.6 | 116.8 | 115.7 | 121.7 | 115.6 | 139.1 / 96.1 / 22.2 / 133.5 | 835445 |
| cut_outside_to_AL | 72.9 / 90.0 | 90.8 | 90.0 | 94.6 | 90.1 | 136.0 / 93.0 / 16.0 / 119.2 | 723680 |
| preInh_0.1 | 63.0 / 77.1 | 62.1 | 46.2 | 80.5 | 77.1 | 107.6 / 72.5 / 4.7 / 71.8 | 430313 |
| preInh_1 | 63.0 / 77.0 | 46.6 | 30.9 | 78.3 | 77.0 | 81.0 / 54.4 / 3.5 / 54.7 | 342364 |
