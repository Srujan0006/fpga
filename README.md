# KV260 Radar DS-CNN Accelerator

Micro-Doppler radar target classification (Drone / Bird / Human / Corner Reflector)
with a depthwise-separable CNN (`RadarDSCNN2D`, 24,612 parameters), implemented as a
fixed-point streaming Vitis HLS accelerator for the AMD Kria KV260
(`xck26-sfvc784-2LV-c`). There is also a Vitis AI DPU flow.

```mermaid
flowchart LR
    IQ[Complex IQ<br/>5 range bins] --> W[256-sample windows]
    W --> S[Top-3 energy bins → STFT<br/>100×100 spectrogram]
    S --> M[RadarDSCNN2D]
    M --> H[Streaming HLS accelerator<br/>ap_fixed 16,6 · one DATAFLOW region]
    H --> L[4 logits]
```

## Results recorded in this repository

| What | Value | Source |
|---|---|---|
| Grouped 5-fold, recording-disjoint (window level) | accuracy 80.57 ± 2.98 %, macro-F1 66.45 ± 5.29 % | `outputs/recordwise_topk3_stride32_cv5_capped8/cross_validation_metrics.json` |
| Same folds, recording level (mean of window logits) | accuracy 86.67 ± 11.18 %, macro-F1 74.04 ± 15.70 % | same file |
| C/RTL co-simulation, optimized build | Pass, 112,020 cycles | `6_hardware/hls/radar_cnn_hls_accel/reports/optimized_vitis2022_2/cosim.rpt` |
| Integrated system, optimized build | 99.999 MHz PL clock, setup WNS +1.149 ns, 98,707 LUT (84.28 %), 599 DSP, 57.5 BRAM tiles | `6_hardware/vivado/optimized/` |
| Accelerator time per frame (cosim cycles ÷ PL clock) | ≈ 1.12 ms | derived from the two rows above |

No measurements from a physical board are included.

## Repository layout

```text
1_data/            dataset format notes and label maps (raw data not included)
2_preprocessing/   windowing, recording-disjoint split, spectrogram caches
3_training/        training and grouped cross-validation
4_evaluation/      evaluation, comparisons, ONNX validation, plots
5_quantization/    Vitis AI quantization and DPU compilation
6_hardware/
  hls/radar_cnn_hls_accel/
    v1_frame_buffered/   frame-buffered reference implementation
    v2_streaming/        streaming DATAFLOW accelerator
    reports/             C-synthesis, co-simulation and IP place-and-route reports
    golden/, tools/      golden samples, weight exporter, comparison tools
  vivado/                block designs, routed reports and XSA for two system builds
7_deployment/kv260_baremetal/   standalone Cortex-A53 test app and generated HLS driver
src/radar2dcnn/    shared library: model, spectrogram, dataset, metrics
scripts/           export, quantization, demo and dataset utilities
tests/             pytest unit tests
outputs/           experiment results, final checkpoint, ONNX and DPU artifacts
docs/              architecture, training, hardware, deployment, results, design iterations
```

## Getting started

```bash
pip install -r requirements_host.txt
python -m pytest
```

Pipeline (the raw dataset path is yours to supply, see [1_data/README.md](1_data/README.md)):

```bash
python 2_preprocessing/make_recordwise_windows.py --input <radar_iq.npy> \
       --range-mode topk_energy_mean --top-k 3 --stride 32 --split-strategy grouped_stratified
python 3_training/train_recordwise.py --model radar_dscnn2d --augmentation \
       --imbalance-strategy capped --max-class-weight 8
python 4_evaluation/eval_recordwise.py
python 3_training/cross_validate_recordwise.py --cache-root outputs/recordwise
```

HLS check on the host (plain `g++`, no Vitis needed):

```bash
cd 6_hardware/hls/radar_cnn_hls_accel/v2_streaming
g++ -std=c++17 -O2 -DRADAR_CNN_SOFTWARE_FLOAT -Wno-unknown-pragmas -o tb_stream tb_stream.cpp radar_cnn_stream.cpp
./tb_stream ../golden/input_samples.txt ../reports/fixed_point_validation/pytorch_reference.csv
```

The testbench compares every streaming stage with the frame-buffered reference,
and the 8 golden samples with the stored PyTorch logits. It finishes with
`ALL CHECKS PASSED` when everything matches.

## Documentation

- [docs/architecture.md](docs/architecture.md): preprocessing, model and accelerator structure
- [docs/training.md](docs/training.md): split, training settings and augmentation
- [docs/hardware.md](docs/hardware.md): HLS and Vivado flow, report index
- [docs/deployment.md](docs/deployment.md): bare-metal test app and DPU flow
- [docs/results.md](docs/results.md): all recorded results with their source files
- [docs/design_iterations.md](docs/design_iterations.md): the design iterations kept in the repository

## Limitations

- The DPU artifacts (`outputs/real/compiled_kv260_dpu/`, `outputs/real/radar_2dcnn_dpu_stride32.onnx`)
  are built from `Radar2DCNN`, a plain 4-layer CNN with single-range-bin input. They are not built from `RadarDSCNN2D`.
- `7_deployment/kv260_baremetal/include/radar_driver_binding.h` stops compilation
  with `#error` until you fill it in from the generated driver in `7_deployment/kv260_baremetal/driver/`.
- The standalone IP's post-route period is 7.021 ns, against a 6.667 ns HLS target
  (`reports/optimized_vitis2022_2/export_impl.rpt`).
- `requirements_host.txt` gives lower bounds only. The exact library versions used for training were not recorded.

## Dataset

The raw dataset is not included. [1_data/README.md](1_data/README.md) describes
the input format the preprocessing expects.
