# HLS accelerator

Vitis HLS implementation of `RadarDSCNN2D` (100×100 spectrogram → 4 logits).

| Path | Contents |
|---|---|
| `v1_frame_buffered/` | Frame-buffered implementation (`radar_cnn_accel`). It stores full feature maps and is used as the numerical reference. |
| `v2_streaming/` | Streaming accelerator (`radar_cnn_stream_full`, plus `_stem` and `_dw1` milestone tops): `radar_cnn_stream.cpp`, `stream_layers.h`, `stream_types.h`, `weights.h`, `tb_stream.cpp`. |
| `config/hardware_config.tcl` | Part `xck26-sfvc784-2LV-c`, clock period 6.667 ns, top-function names. |
| `reports/` | C-synthesis, co-simulation and standalone place-and-route reports for each build. |
| `golden/` | 8 input samples and the matching PyTorch logits and labels. |
| `tools/` | `export_weights_to_hls.py` (folds BatchNorm and writes `weights.h`), PyTorch-vs-HLS comparison scripts. |

## Numeric types

```cpp
typedef ap_fixed<16, 6>  data_t;   // activations and weights
typedef ap_fixed<32, 12> acc_t;    // accumulators
```

Defining `RADAR_CNN_SOFTWARE_FLOAT` switches both to `float` for host builds.
Each stage accumulates from the bias in ascending channel and kernel order, then
casts to `data_t` and applies ReLU. The frame-buffered reference uses the same
order.

## Host check

```bash
cd v2_streaming
g++ -std=c++17 -O2 -DRADAR_CNN_SOFTWARE_FLOAT -Wno-unknown-pragmas -o tb_stream tb_stream.cpp radar_cnn_stream.cpp
./tb_stream ../golden/input_samples.txt ../reports/fixed_point_validation/pytorch_reference.csv
```

The testbench prints `MAX_ERROR` / `MISMATCHES` for every stage against the
reference, then compares the 8 golden samples with PyTorch (tolerance 2e-4). It
ends with `ALL CHECKS PASSED (failures=0)` when everything matches.

## Vitis HLS flow

```bash
cd v2_streaming
RADAR_CNN_HLS_MODE=all vitis_hls -f run_hls_full.tcl   # csim | synth | cosim | all
vitis_hls -f run_export.tcl
```

## Regenerating weights

```bash
python 6_hardware/hls/radar_cnn_hls_accel/tools/export_weights_to_hls.py \
  --checkpoint outputs/final_model/radar_dscnn2d_topk3_capped8_best.pth \
  --output 6_hardware/hls/radar_cnn_hls_accel/v2_streaming/weights.h
```

The exporter writes `#include "radar_cnn_hls.h"`. The streaming copy of
`weights.h` includes `radar_cnn_stream.h` instead, and the numeric values are the same.
