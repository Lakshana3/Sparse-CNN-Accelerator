# Sparse CNN Accelerator — RTL design and ASIC implementation

M.E. VLSI Design final-year project (2025).

Designed a sparsity-aware CNN accelerator using pipelined Radix-4 Booth multiply-accumulate units, shared Booth pre-encoding and mask-based activation selection. RTL simulation and a representative single-block ASIC implementation were carried out using Verilog, Icarus Verilog, OpenLane2 and the SKY130 PDK.

## Original design (2025)

- Radix-4 Booth multiplier with shared pre-encoding to reduce the number of partial products.
- Mask-based activation selection and dynamic sparsity gating.
- Pipelined MAC datapath and a 16-engine architecture with eight processing blocks per engine (128 blocks).
- RTL testbench and simulation of selected sparsity patterns.
- Physical implementation of a representative single block using OpenLane2, including synthesis, floorplanning, placement, clock-tree synthesis and routing.

The original academic material is retained in [Code/](Code/), [docs/](docs/) and [openlane/](openlane/).

## Physical implementation results

The saved original OpenLane 2.1.11 run used SKY130A and a 15 ns clock constraint for the top module `sparse_cnn_accelerator_single`, with external shared mask and Booth encoding inputs.

| Parameter | Original single-block result |
|---|---:|
| Die area | 75,321.5 µm² |
| Standard-cell area | 35,547.8 µm² |
| Standard-cell utilization | 53.9% |
| Estimated total power | 11.44 mW |
| Target clock period | 15 ns |
| Setup WNS / TNS (reported slow corner) | 0 / 0 ns |
| Worst hold slack (same corner) | +0.23 ns |
| Detailed routing DRC errors | 0 |
| Magic DRC errors | 0 |
| Netgen LVS errors (saved LVS state) | 0 |

These measurements are from the original saved notebook results, not a new implementation run. Four antenna-violating nets/pins and electrical violations (1,416 slew, 86 fanout and 2 capacitance violations at the reported corner) remained. The 15 ns period is a clock target, not a measured maximum frequency; power is an estimate under the recorded run assumptions. These are single-block results, not full-array PPA or complete signoff.

See the [OpenLane implementation notes](openlane/README.md) for the original metrics, corner details and limitations, and the [uploaded notebook source archive](openlane/archive/Sparse_CNN_Accelerator_v2_uploaded_source.ipynb).

## Further RTL verification and implementation (December 2026)

A separate [RTL revision](corrected/README.md) addresses arithmetic, mask handling, clock gating and valid alignment identified after the original academic submission. It retains the full external interface. The original RTL and academic testbench remain unchanged.

- [Functional regression](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50462266173): 65,536 signed Booth products and 18,592 full-array block comparisons passed; includes all 256 mask values, reset, valid alignment and signed overflow checks.
- [Full-array generic Yosys synthesis](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50479775331): 16 engines × 8 blocks, 1,024 Booth multiplier instances and 797,168 generic logic cells. Structural checks passed; 384 warnings were reported. These are generic synthesis counts, not SKY130 mapped area.
- [Full-array OpenLane configuration](openlane-full-array.json) and [implementation instructions](openlane/README.md).

Full-array SKY130 placement, routing, timing, power, DRC and LVS signoff remain pending. The original single-block physical results do not transfer to the revised RTL or entire array.

## Repository structure

- [Code/](Code/) — original Verilog RTL and testbench.
- [docs/](docs/) — original project report and references.
- [openlane/](openlane/) — original OpenLane notebooks, implementation notes and configuration.
- [corrected/](corrected/) — December 2026 RTL and verification files.

## References

Key papers and documentation used in this project are listed in the docs folder and at the end of the original report.

## License

This project is released under the MIT License.

## Acknowledgements

- Faculty and guides from APEC
- OpenLane, SkyWater and open-source EDA communities
