# MT: cut at 1000 ms after the state is established (110 records, 5 seeds)

| group | cut | edges | before cut (0.1-1 s): PN / LN-exc / DLMn / FR1 / SLP314 / CX / PPL1 | late (2-3 s): PN / LN-exc / DLMn / FR1 / SLP314 / CX / PPL1 | late > 20 Hz (main readout) |
|---|---|---|---|---|---|
| refitv2_N1_mu|food | blank | 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0/5 (DLMn) |
| refitv2_N1_mu|food | pulse_nocut | 0 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 107 / 133 / 0 / 1 / 6 | 4/5 (DLMn) |
| refitv2_N1_mu|food | DN_out | 151945 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 91 / 133 / 0 / 1 / 6 | 4/5 (DLMn) |
| refitv2_N1_mu|food | AN_out | 209249 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 108 / 133 / 0 / 1 / 6 | 4/5 (DLMn) |
| refitv2_N1_mu|food | DN_AN_out | 361194 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 91 / 133 / 0 / 1 / 6 | 4/5 (DLMn) |
| refitv2_N1_mu|food | CX_to_CX | 118947 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 107 / 0 / 0 / 0 / 0 | 4/5 (DLMn) |
| refitv2_N1_mu|food | LH_SLP_out | 121656 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 107 / 133 / 0 / 1 / 6 | 4/5 (DLMn) |
| refitv2_N1_mu|food | VNCint_rec | 413639 | 0 / 1 / 90 / 128 / 0 / 2 / 7 | 0 / 0 / 3 / 133 / 0 / 1 / 6 | 0/5 (DLMn) |
| candM|dm1 | blank | 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0/5 (LN_exc) |
| candM|dm1 | pulse_nocut | 0 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 5/5 (LN_exc) |
| candM|dm1 | excLN_to_LN | 8540 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0/5 (LN_exc) |
| candM|dm1 | excLN_out_all | 23369 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0/5 (LN_exc) |
| candM|dm1 | PN_to_LN | 13249 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 5/5 (LN_exc) |
| candM|dm1 | LN_to_LN | 13630 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0/5 (LN_exc) |
| candM|dm1 | excLN_to_PN | 10734 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 0 / 115 / 0 / 0 / 0 / 0 / 0 | 5/5 (LN_exc) |
| intact|dm1 | blank | 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 / 0 / 0 | 0/5 (PN_all) |
| intact|dm1 | pulse_nocut | 0 | 77 / 135 / 150 / 214 / 65 / 18 / 90 | 77 / 135 / 147 / 218 / 64 / 20 / 87 | 5/5 (PN_all) |
| intact|dm1 | excLN_to_LN | 8540 | 77 / 135 / 150 / 214 / 65 / 18 / 90 | 87 / 111 / 153 / 217 / 67 / 21 / 109 | 5/5 (PN_all) |
| intact|dm1 | excLN_out_all | 23369 | 77 / 135 / 150 / 214 / 65 / 18 / 90 | 0 / 0 / 142 / 212 / 121 / 14 / 32 | 0/5 (PN_all) |
| intact|dm1 | PN_to_LN | 13249 | 77 / 135 / 150 / 214 / 65 / 18 / 90 | 79 / 115 / 147 / 216 / 66 / 19 / 80 | 5/5 (PN_all) |
| intact|dm1 | LN_to_LN | 13630 | 77 / 135 / 150 / 214 / 65 / 18 / 90 | 85 / 124 / 152 / 219 / 54 / 21 / 104 | 5/5 (PN_all) |
| intact|dm1 | excLN_to_PN | 10734 | 77 / 135 / 150 / 214 / 65 / 18 / 90 | 0 / 115 / 140 / 213 / 119 / 15 / 33 | 0/5 (PN_all) |
