# ASIC Implementation of a Sparse CNN Accelerator Block using OpenLane and Sky130 PDK

> **Technical audit notice (December 2026):** The academic RTL in `Code/` and its historical implementation results are preserved, but arithmetic, mask handling, clock gating and valid alignment defects were identified. A correctness-first revision and independent tests are in [`corrected/`](corrected/README.md); its performance is not yet established. The [19 December GitHub Actions regression](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50462266173) passed 65,536 signed Booth products, 18,592 full-array block comparisons and a reduced Yosys synthesis check.

## Overview
This repository contains the RTL design, simulation, and ASIC implementation flow for a sparsity-aware, pipelined Radix-4 Booth multiplier block, optimized for efficient convolutional neural network (CNN) acceleration. The academic project explored dynamic sparsity gating, Booth pre-encoding and pipelined MAC units; the original functional and PPA claims require revalidation.

## Features
- Sparsity-aware multiplier: Skips zero-valued operations using mask-based gating.
- Radix-4 Booth pre-encoding: Reduces the number of partial products for energy and area savings.
- Pipelined MAC array: Supports high throughput and efficient clock gating.
- Verification: Functional testing with Icarus Verilog; simulation waveforms viewable in EPWave.
- Open-source ASIC flow: RTL-to-GDSII flow managed with OpenLane2 and SkyWater 130nm PDK.

## Directory Structure

├── Code/                # Verilog RTL source files and testbenches

├── openlane/           # OpenLane2 configuration and results

├── docs/               # Project report and documentation

└── README.md           # This file

## Historical academic implementation results (not validated for the corrected RTL)
- Area: 75,321.5 μm² (optimized block)
- Utilization: 53.9%
- Total Power: 11.44 mW
- Timing: 0 setup violations, WHS = +0.23 ns
- See report for more results and analysis.

## References
Key papers and documentation used in this project are listed in the /docs folder and at the end of the report.

## License
This project is released under the MIT License.

## Acknowledgements
- Faculty and guides from APEC
- OpenLane, SkyWater, and open-source EDA communities
