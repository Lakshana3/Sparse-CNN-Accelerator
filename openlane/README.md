# OpenLane implementation

## Original final-year project (single-block physical implementation)

The original notebooks and reports are preserved. The uploaded V2 notebook differs from the V2 file previously committed, so a separate [source-only archive](archive/Sparse_CNN_Accelerator_v2_uploaded_source.ipynb) preserves its code and Markdown without bulky image/log outputs or session metadata. Original uploaded Git blob SHA-1: `c11cf2b2079353e8f49a1a4bbd6bd02e6f7d1b57`.

The notebook used OpenLane **2.1.11**, Sky130A, and a **15 ns** clock constraint. Its implemented top was `sparse_cnn_accelerator_single`, with external shared mask/Booth encoding inputs. It was **not** the full 16-engine array.

| Historical saved metric | Result |
|---|---:|
| Die area | 75,321.5 µm² |
| Standard-cell area | 35,547.8 µm² |
| Standard-cell utilization | 53.8761% |
| Estimated total power | 11.4446 mW |
| Estimated leakage | 42.923 nW |
| Setup WNS/TNS at nom_ss_100C_1v60 | 0 / 0 ns |
| Hold worst slack at that corner | +0.228898 ns |
| Detailed routing DRC errors | 0 |
| Magic DRC errors | 0 |
| Netgen LVS errors | 0 |
| Antenna violating nets/pins | 4 / 4 |
| Max slew/fanout/capacitance violations (reported corner) | 1416 / 86 / 2 |

These are extracted from saved notebook states, not independently reproduced. The final summary cell used a pre-LVS state and incorrect metric key; the actual LVS state reports zero errors and a unique circuit match. Detailed routing and Magic DRC passed in that saved state, but antenna and electrical violations remain. The attempted post-CTS resizing output was not passed to global routing, and the summary frequency formula incorrectly assumed 10 ns rather than 15 ns. The 15 ns constraint is a **66.667 MHz target**, not demonstrated maximum operating frequency. Power depends on the activity and corner assumptions; do not extrapolate single-block PPA to the complete array.

## Corrected full 16-engine × 8-block implementation target

The new [configuration](../openlane-full-array.json) selects only `corrected/cnn.v` and its default top `sparse_cnn_accelerator_top` (16 engines, 8 blocks each; **128 blocks**). It preserves the full original external bus interface (16 valid input bits, 640 packed weight/mask bits, 512 shared activation bits, 2,304 result bits, 128 valid output bits, clock and reset). Neither legacy single-block RTL nor the reduced synthesis parameters are used.

The 15 ns clock constraint, Sky130A, KLayout streamout and historical synthesis options are starting points; 40% target core utilization is a conservative initial choice, not a result. The very wide I/O buses are core-level macro signals, not a feasible packaged pad ring without further serialization/pad planning.

### Run RTL to GDSII
Install OpenLane 2.1.11 with its supported Nix or Docker environment. From the repository root:
```sh
openlane --pdk sky130A openlane-full-array.json
```
Or, with Docker and the Python package:
```sh
python3 -m pip install openlane==2.1.11
openlane --dockerized --pdk sky130A openlane-full-array.json
```
See [OpenLane configuration](https://openlane2.readthedocs.io/en/stable/reference/configuration.html) and [installation](https://openlane2.readthedocs.io/en/latest/getting_started/installation_overview.html).

The Classic flow runs synthesis, floorplanning, placement, CTS, routing, extraction, STA, streamout and physical checks as configured. Use the final run metrics and reports, verify all corners and check antenna/electrical violations as well as DRC/LVS. Update floorplan and constraints if pin placement, timing or routing fails. Preserve the tool/PDK revision, input constraints and activity assumptions with any new results.

A full-array CI synthesis check and an on-demand physical implementation workflow are provided. The latter can be started from GitHub Actions or run locally; it may require substantial time, memory and disk space. No corrected full-array GDS, PPA or physical signoff result is claimed until the flow completes and reports are reviewed. The full-array functional regression is separate from physical verification.

## Full-array generic synthesis result (19 December 2026)
[CI run 50479775331](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50479775331) passed the full 16×8 synthesis and `check -assert` without parameter overrides. Yosys reported 797,168 generic cells across the hierarchy, including 1,024 Booth multiplier instances and 64 encoder instances, 3,602 top-level port bits, and approximately 2.0 GB peak memory. There were 384 warning messages, so this is a synthesis smoke test, not a warning-free signoff. The count is generic logic, **not** Sky130 mapped cell count or area. Full P&R remains unverified. The standard public runner has 4 vCPUs, 16 GB RAM and 14 GB SSD; the manual workflow limits the job to 180 minutes, physical step to 165 minutes and artifact retention to 3 days, with bounded diagnostic output. Large final directories may be omitted from artifacts to limit storage.
