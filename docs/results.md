# Results

Each value below is copied from the file listed beside it.

## Classification

### Grouped 5-fold cross-validation (recording-disjoint)

Source: `outputs/recordwise_topk3_stride32_cv5_capped8/cross_validation_metrics.json`
(5 outer folds, 4 inner folds, seed 42, capped class weights with max 8.0)

| Fold | Window acc | Window macro-F1 | Recording acc | Recording macro-F1 |
|---|---:|---:|---:|---:|
| 1 | 84.93 % | 75.39 % | 91.67 % | 73.53 % |
| 2 | 81.47 % | 62.65 % | 75.00 % | 62.25 % |
| 3 | 79.96 % | 65.82 % | 91.67 % | 73.53 % |
| 4 | 76.74 % | 62.32 % | 75.00 % | 60.90 % |
| 5 | 79.78 % | 66.07 % | 100.0 % | 100.0 % |
| Mean ± std | 80.57 ± 2.98 | 66.45 ± 5.29 | 86.67 ± 11.18 | 74.04 ± 15.70 |

Weighted F1: window 83.24 ± 2.49 %, recording 83.39 ± 12.67 %.

### Final checkpoint

`outputs/final_model/train_config.json` records the following for
`radar_dscnn2d_topk3_capped8_best.pth`:

- SHA-256 `458bc509a74fdb9863d5ac74287cba2f5d28c8f4b7701a9c2e0cefd7530a9738`
- selected by validation macro-F1 (0.784, epoch 35), with
  `test_metrics_used_for_selection: false`
- AdamW, lr 1e-3, weight decay 1e-4, batch 32, 47 of 100 epochs completed

### Other recorded experiments

| Experiment | Split | Accuracy | Macro-F1 | Source |
|---|---|---:|---:|---|
| `Radar2DCNN`, max range bin, stride 32 | window-level split | 96.93 % | 92.54 % | `outputs/recordwise/comparison.md` |
| `Radar2DCNN`, max range bin | row index mod 3 | 43.74 % | 52.79 % | `outputs/recordwise/comparison.md` |
| DS-CNN, inverse-frequency weights | grouped single split | 75.31 % | 54.81 % | `outputs/imbalance_strategy_comparison/comparison.md` |
| DS-CNN, weighted sampler only | grouped single split | 88.53 % | 59.55 % | same |
| DS-CNN, capped weights (8) | grouped single split | 94.01 % | 64.03 % | same |

The grouped single split has 41 / 9 / 9 recordings for train / validation / test
(`outputs/recordwise_topk3_stride32/split_manifest.json`).

## Numerical checks

| Check | Result | Source |
|---|---|---|
| Host-float HLS kernel vs PyTorch, one sample per class | max error ≤ 8.94e-7 | `outputs/evidence/hls_host_float_class*.json` |
| Streaming kernel vs frame-buffered reference (host float) | every stage max error 0 | `v2_streaming/tb_stream.cpp` output |
| Streaming kernel vs stored PyTorch logits, 8 golden samples | max error 4.29e-6; predictions equal PyTorch on 8/8 | same |
| PyTorch predictions vs labels, 8 golden samples | 6 / 8 correct | `golden/pytorch_reference.json` |
| ONNX vs PyTorch (`Radar2DCNN`) | max error 2.62e-6 | `outputs/evidence/onnx_validation.json` |

## Hardware

Sources: `6_hardware/hls/radar_cnn_hls_accel/reports/*/` and `6_hardware/vivado/*/`.

### HLS

| | Frame-buffered | Streaming baseline | Streaming optimized |
|---|---:|---:|---:|
| Tool | Vitis HLS 2025.1 | Vitis HLS 2025.1 | Vitis HLS 2022.2 |
| C-synth latency | 1,156,505 cycles | 160,051 cycles | 80,056 cycles |
| C-synth BRAM_18K | 1,625 (564 %) | 57 | 60 |
| C-synth DSP | 817 | 1,174 | 1,018 |
| C/RTL co-simulation | — | Pass, 224,411 cycles | Pass, 112,020 cycles |
| Standalone IP post-route | — | — | 95,735 LUT, 599 DSP, 115 BRAM, 7.021 ns |

### Integrated Vivado systems

| | Baseline | Optimized |
|---|---:|---:|
| PL clock (`pl_clk0`) | 99.999 MHz | 99.999 MHz |
| Setup WNS / hold WHS | +0.068 / +0.010 ns | +1.149 / +0.010 ns |
| LUT | 97,365 (83.13 %) | 98,707 (84.28 %) |
| FF | 71,696 (30.61 %) | 69,227 (29.55 %) |
| BRAM tiles | 25.5 (17.71 %) | 57.5 (39.93 %) |
| DSP | 681 (54.57 %) | 599 (48.00 %) |
| URAM | 0 | 0 |
| Vivado power estimate | 4.196 W | 3.712 W |
| Co-sim cycles ÷ PL clock | 2.24 ms | 1.12 ms |
