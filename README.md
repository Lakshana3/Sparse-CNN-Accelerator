# Sparse CNN Accelerator — 16-engine RTL and Sky130 ASIC flow

> **Technical audit notice (December 2026):** The academic RTL in `Code/` and its historical implementation results are preserved, but arithmetic, mask handling, clock gating and valid alignment defects were identified. A correctness-first revision and independent tests are in [`corrected/`](corrected/README.md); its performance is not yet established. The [19 December GitHub Actions regression](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50462266173) passed 65,536 signed Booth products, 18,592 full-array block comparisons and a reduced Yosys synthesis check.

## Overview
This repository contains the RTL design, simulation, and ASIC implementation flow for a sparsity-aware, pipelined Radix-4 Booth multiplier block, optimized for efficient convolutional neural network (CNN) acceleration. The academic project explored dynamic sparsity gating, Booth pre-encoding and pipelined MAC units; the original functional and PPA claims require revalidation.

## Features
- Sparsity-aware multiplier: Skips zero-valued operations using mask-based gating.
- Radix-4 Booth pre-encoding: Reduces the number of partial products for energy and area savings.
- Pipelined MAC array: The corrected design uses registered enables and parallel groups; power savings have not been re-measured.
- Verification: Functional testing with Icarus Verilog; simulation waveforms viewable in EPWave.
- Open-source ASIC flow: RTL-to-GDSII flow managed with OpenLane2 and SkyWater 130nm PDK.

## Directory Structure

├── Code/                # Verilog RTL source files and testbenches

├── openlane/           # OpenLane2 configuration and results

├── docs/               # Project report and documentation

└── README.md           # This file

## Implementation status
- **Original academic work:** Physical results were for a single block using OpenLane 2.1.11 and Sky130A. See [historical results and limitations](openlane/README.md).
- **Corrected full design:** 16 engines × 8 blocks = 128 blocks, default RTL parameters. Functional regression tested the complete array. [Full-array generic synthesis passed](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50479775331) with 797,168 generic logic cells; the dedicated OpenLane physical flow is configured, but corrected physical PPA and signoff are pending.
- [Full 16-engine OpenLane configuration](openlane-full-array.json) and [reproduction instructions](openlane/README.md).
- [Uploaded original notebook source archive](openlane/archive/Sparse_CNN_Accelerator_v2_uploaded_source.ipynb). Existing notebooks remain intact.

## References
Key papers and documentation used in this project are listed in the /docs folder and at the end of the report.

## License
This project is released under the MIT License.

## Acknowledgements
- Faculty and guides from APEC
- OpenLane, SkyWater, and open-source EDA communities
