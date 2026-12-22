# Correctness-first RTL revision (December 2026)

The original M.E. implementation, reports, notebooks, screenshots and testbench remain unchanged. This December 2026 revision addresses correctness issues identified after the original academic submission.

## Interface contract and assumptions
- Default 16 engines, 8 independent activation banks per engine. An enabled engine accepts a new 40-bit weight/mask word every rising edge, and all engines share the 512-bit activation input.
- Weight bytes are bits 39:8, low-byte first; mask bits 7:0 select active activation bytes. For each set mask bit in ascending order, multiply the signed activation by signed weight byte rank modulo 4. Both groups of up to four activations use the same four weights. Missing lanes contribute zero. This is an explicit interpretation of the historical compact-four-weights format, not a claim to run arbitrary convolution layers.
- Accept at rising edge n, publish 8 corresponding block results and individual valid bits at edge n+7. No backpressure. Invalid output data is held; only valid entries are meaningful.
- Accumulate in 19 signed bits, output the low 18 bits (two's-complement modular wrap for the +131072 edge case). The historical top-level port width is unchanged. Reset is asynchronously asserted; deassertion must satisfy hardware timing constraints.
- Shared radix-4 Booth recoding and signed 10-bit partial products. Dense input groups are processed in parallel, with registered clock enables rather than raw combinational clock gating. This changes area, throughput/resource balance and power; historical PPA does not transfer.

## Reproduce
From the repository root, with Icarus Verilog and Yosys installed:
```sh
iverilog -g2012 -s tb_booth_exhaustive -o /tmp/booth corrected/cnn.v corrected/tb_cnn.sv
vvp /tmp/booth
iverilog -g2012 -s tb_cnn -o /tmp/cnn corrected/cnn.v corrected/tb_cnn.sv
vvp /tmp/cnn
yosys -Q -p 'read_verilog -sv corrected/cnn.v; chparam -set ENGINES 1 -set BLOCKS 1 sparse_cnn_accelerator_top; hierarchy -check -top sparse_cnn_accelerator_top; synth -top sparse_cnn_accelerator_top; check -assert; stat'
```
Only compile files in corrected/ for this revision; its top module has the same interface name as the legacy implementation.

The testbench checks all 65,536 signed products, all 256 masks, inactive-engine valid bits, overflow behavior, random changing inputs, reset with in-flight data, and the seven-edge latency. GitHub Actions completed successfully on 19 December 2026 ([run and logs](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50462266173), tested RTL commit `b0d0fb203359148cfd19554545231f52332a6f84`). Exhaustive Booth: 65,536 products; full-array scoreboard: 539 cycles and 18,592 valid block results; reduced 1-engine/1-block Yosys synthesis `check -assert`: zero reported problems. Subsequent documentation updates do not alter the tested source. The reduced synthesis sanity check is not full-chip RTL-to-GDS or timing/DRC/LVS signoff.

## Next steps
Confirm the compact-weight semantics against the original algorithm/report; run independent full-scale synthesis, physical implementation, and timing/DRC/LVS; measure power under defined activity and compare against an equivalent baseline. No new power, area or frequency claim.

## Full-array physical implementation
The [OpenLane configuration](../openlane-full-array.json) targets all 16 engines and 8 blocks per engine, without parameter overrides. See [implementation notes](../openlane/README.md). The full generic synthesis CI step is distinct from the original reduced check; new physical results remain pending.

## Full-array generic synthesis result (19 December 2026)
[CI run 50479775331](https://github.com/Lakshana3/Sparse-CNN-Accelerator/actions/runs/50479775331) passed the full 16×8 synthesis and `check -assert` without parameter overrides. Yosys reported 797,168 generic cells across the hierarchy, including 1,024 Booth multiplier instances and 64 encoder instances, 3,602 top-level port bits, and approximately 2.0 GB peak memory. There were 384 warning messages, so this is a synthesis smoke test, not a warning-free signoff. The count is generic logic, **not** Sky130 mapped cell count or area. Full P&R remains unverified. The standard public runner has 4 vCPUs, 16 GB RAM and 14 GB SSD; the manual workflow limits the job to 180 minutes, physical step to 165 minutes and artifact retention to 3 days, with bounded diagnostic output. Large final directories may be omitted from artifacts to limit storage.
