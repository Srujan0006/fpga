# Hardware flow

Target part: `xck26-sfvc784-2LV-c`. The part, the 6.667 ns HLS clock target and
the top-function names are set in
`6_hardware/hls/radar_cnn_hls_accel/config/hardware_config.tcl`.

## 1. Host check (no Vitis)

```bash
cd 6_hardware/hls/radar_cnn_hls_accel/v2_streaming
g++ -std=c++17 -O2 -DRADAR_CNN_SOFTWARE_FLOAT -Wno-unknown-pragmas -o tb_stream tb_stream.cpp radar_cnn_stream.cpp
./tb_stream ../golden/input_samples.txt ../reports/fixed_point_validation/pytorch_reference.csv
```

`-DRADAR_CNN_SOFTWARE_FLOAT` builds the same kernel source with `float` types and
a software `hls::stream`.

## 2. Vitis HLS

```bash
cd 6_hardware/hls/radar_cnn_hls_accel/v2_streaming
RADAR_CNN_HLS_MODE=all vitis_hls -f run_hls_full.tcl   # csim | synth | cosim | all
vitis_hls -f run_export.tcl                            # IP export and standalone place and route
```

`run_hls_stream.tcl` (stem only) and `run_hls_dw1.tcl` (stem + DW1) build the
smaller milestone kernels, each in its own solution. `run_cosim.ps1` and
`run_export.ps1` are PowerShell wrappers that run from their own folder.

## 3. Vivado system

Each folder under `6_hardware/vivado/` holds a block design (`.bd`), routed
timing, utilization and power reports, and the exported `.xsa`. The XSA includes
the bitstream.

The block designs connect:

- the Zynq UltraScale+ PS, with `pl_clk0` at 99.999 MHz (100 MHz requested) and UART1 enabled;
- `M_AXI_HPM0_FPD` → AXI SmartConnect → accelerator `s_axi_control` at
  `0xA0000000` (64 KB);
- accelerator `m_axi_gmem0` / `m_axi_gmem1` → `S_AXI_HPC0_FPD` → DDR;
- the accelerator interrupt → `pl_ps_irq0`.

## Report index

| Build | HLS reports | Vivado system |
|---|---|---|
| Frame-buffered (`radar_cnn_accel`) | `reports/frame_buffered_vitis2025_1/` | — |
| Streaming baseline | `reports/baseline_vitis2025_1/` | `vivado/baseline_100mhz/` |
| Streaming optimized | `reports/optimized_vitis2022_2/` | `vivado/optimized/` |

The two streaming builds share the same source structure but use different
unroll factors. The module names in each `csynth.rpt` show them. For example,
`pointwise_conv_stream_16_32_10000_8_4` in the baseline becomes `..._8_8` in the
optimized build.
