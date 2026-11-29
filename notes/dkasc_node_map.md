# DKASC network nodes → physical sites

Source: the source-ID values in the DKASC download form (https://dkasolarcentre.com.au/download?location=alice-springs), checked 2026-11-29.
The leading number of each raw column (for example `93_DKA_M4_A_Phase_...`) is the DKASC source ID.

| Node | Source ID | DKASC site | Technology |
|---|---|---|---|
| M1_A | 100 | 16A | BP Solar 2.0 kW poly-Si, fixed, north |
| M2_C | 71 | 18 | SunPower 5.2 kW mono-Si, fixed |
| M3_A | 90 | 14 | Kyocera 5.4 kW poly-Si, fixed |
| M4_A | 93 | 8 | Kaneka 6.0 kW amorphous Si, fixed |
| M4_B | 69 | 17 | Sanyo 6.3 kW HIT, fixed |
| M4_C | 218 | 9A | Solibro 5.2 kW CIGS, fixed (2017) |
| M5_A | 70 | 3 | BP Solar 5.0 kW poly-Si, roof |
| M5_B | 84 | 12 | BP Solar 5.1 kW mono-Si, fixed |
| M5_C | 106 | 11 | BP Solar 5.0 kW poly-Si, fixed |
| M6_A | 79 | 7 | First Solar 7.0 kW CdTe, fixed |
| M6_B | 92 | 13 | Trina 5.3 kW mono-Si, fixed |
| M7_A | 85 | 10 | SunPower 5.8 kW mono-Si, fixed |

Caveats
- `M4_C` is ambiguous in the loader: source 99 (Solco, discontinued 2017) and source 218 (Solibro 9A, `Phase_II`) both rename to `M4_C` in `io_dkasc.extract_pr`. Source 218 is assumed to be the one selected, because 99 has no 2019–2021 data. Confirm in Phase 1 and rename by site.
- Nodes sharing a meter (M4: sites 8, 17, 9A; M5: sites 3, 11, 12; M6: sites 7, 13) share metering hardware, so a meter fault would hit them together.
