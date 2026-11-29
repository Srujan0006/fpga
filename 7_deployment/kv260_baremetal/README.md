# KV260 bare-metal radar CNN deployment

This package runs the packaged `radar_cnn_stream_full`-class IP from a 64-bit
standalone Cortex-A53 application over AXI4-Lite, with input/output buffers in
DDR accessed through non-coherent HP0_FPD. It uses polling, static aligned
storage, cache maintenance, and no Linux, DMA, allocation, interrupts, or
floating-point printing.

## Prerequisites and hardware contract

The Vivado design in `6_hardware/vivado/optimized/` targets `xck26-sfvc784-2LV-c` and
exports `v3_wrapper.xsa` (bitstream included). The accelerator's `s_axi_control` is at
`0xA000_0000`, the PL clock is `pl_clk0` (99.999 MHz), the interrupt goes to
`pl_ps_irq0`, and data goes through `S_AXI_HPC0_FPD`. Generate a Vitis platform for
`psu_cortexa53_0`, 64-bit standalone, from that XSA.

The generated driver identifiers for `include/radar_driver_binding.h` are
(from the packaged IP's generated driver, checked in under `driver/radar_cnn_stream_full_v1_0/`):
instance type `XRadar_cnn_stream_full`, device-ID macro
`XPAR_XRADAR_CNN_STREAM_FULL_0_DEVICE_ID`,
`XRadar_cnn_stream_full_Initialize`, `_Set_input_r(u64)`, `_Set_logits(u64)`,
`_Start`, `_IsDone`, `_IsIdle`, plus the `_InterruptGlobalEnable/Disable`,
`_InterruptEnable/Disable/Clear/GetEnabled/GetStatus` family (unused by this
MVP). Register map: 0x00 AP_CTRL, 0x04 GIE, 0x08 IER, 0x0C ISR,
0x10/0x14 input_r, 0x1C/0x20 logits. Verify against the platform's generated
`xparameters.h` after the BSP build. Do not rename driver files.

Add these application sources to Vitis:

- `src/main.c`
- `src/radar_accelerator.c`
- `src/radar_fixed_point.c`

Add `7_deployment/kv260_baremetal/include` as an include directory. Keep the
Vitis workspace outside this repository.

## Fixed-point golden data

Both final HLS headers define `data_t` as
`ap_fixed<16,6,AP_TRN,AP_WRAP>` (10 fractional bits, scale 1024). `include/radar_test_vector.h`
holds a synthetic smoke-test input. `include/radar_expected_logits.h` holds its expected
raw logits `[-2703, 4557, -8259, 888]` (class 1). The header comment says these come
from a Vitis 2025.1 `ap_fixed` C simulation. This vector checks the interface, not
accuracy.

`tools/export_test_vector.py` turns raw signed int16 input and logit files (raw
`ap_fixed` bit patterns, `--raw-input`, `--raw-logits`, `--metadata`) into these two
headers. No script in this repository produces the raw files; they have to be
written from a fixed-point C simulation.

## Correctness and timing

Correctness requires all four raw hardware logits to match the fixed-point HLS
reference (zero raw tolerance) and argmax to match the expected prediction.
Terminal output includes raw/decoded actual and expected logits, differences,
class names, `PASS`/`FAIL`, 10 warm-ups, 100 measured runs, min/max/average, and
inferences per second. The CSV-friendly summary is intended for the results
template.

Measured accelerator latency is strictly the interval from the generated start
call through observation of generated done. Address setup, cache operations,
and decoding are excluded. No co-simulation cycle count is presented as board
latency.

## Before running on the board

1. Build the standalone platform from the XSA.
2. Fill in `include/radar_driver_binding.h` from the generated driver
   (`driver/radar_cnn_stream_full_v1_0/src/xradar_cnn_stream_full.h`).



See `docs/VITIS_GUI_SETUP.md`, `docs/BOARD_TEST_CHECKLIST.md` and `docs/TROUBLESHOOTING.md`.
