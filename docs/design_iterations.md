# Design iterations in this repository

The repository keeps the outputs of several stages of the project. This page
lists them in pipeline order, with the files that document each one.

## Model and validation

| Iteration | What changed | Evidence |
|---|---|---|
| 1. `Radar2DCNN`, window-level split | Plain 4-layer CNN on single max-energy-bin spectrograms. Windows split without grouping by recording. | `outputs/real/train_max_*` (test accuracy 10.1–97.7 % across imbalance variants) |
| 2. DPU-compatible head | 1×1 convolution classifier instead of `Linear`. The compiled model has one DPU subgraph. | `outputs/real/compiled_kv260_dpu/meta.json`, `outputs/evidence/xmodel_subgraph_mapping.txt` |
| 3. Recording-disjoint split | Each recording goes entirely to train, validation or test (row index mod 3). Same model family drops to 43.74 % accuracy. | `outputs/recordwise/` |
| 4. Grouped stratified split, top-3 bins, DS-CNN | Stratified split by recording (0.70 / 0.15 / 0.15), top-3 energy-bin spectrograms, `RadarDSCNN2D`, training-only augmentation. | `outputs/recordwise_topk3_stride32/` |
| 5. Class-imbalance strategies | Inverse-frequency weights, weighted sampler, capped weights. Capped weights (max 8) give the best macro-F1. | `outputs/imbalance_strategy_comparison/`, `outputs/recordwise_topk3_stride32_capped8/` |
| 6. Grouped 5-fold cross-validation | Final evaluation protocol with zero recording overlap in every fold. | `outputs/recordwise_topk3_stride32_cv5_capped8/` |

## Hardware

| Iteration | What changed | Evidence |
|---|---|---|
| A. Frame-buffered HLS (`v1_frame_buffered/`) | Each layer writes a full feature map before the next starts. C-synth needs 1,625 BRAM_18K (564 % of the device). Kept as the numerical reference. | `reports/frame_buffered_vitis2025_1/csynth.rpt` |
| B. Streaming DATAFLOW, baseline unroll | One DATAFLOW region with FIFO streams, line buffers instead of feature maps, shift-register FIFOs, flattened depthwise pipelines. 57 BRAM_18K; co-sim 224,411 cycles; integrated at 99.999 MHz with WNS +0.068 ns. | `reports/baseline_vitis2025_1/`, `vivado/baseline_100mhz/` |
| C. Streaming, rebalanced unroll (`v2_streaming/`) | Pointwise tiles 8×4 → 8×8 in blocks 1–3 and 8×2 → 8×4 in block 4. Depthwise lanes 16/8/8/8 → 8/4/2/2. Co-sim 112,020 cycles; DSP 1,174 → 1,018 (C-synth); integrated at 99.999 MHz with WNS +1.149 ns. | `reports/optimized_vitis2022_2/`, `vivado/optimized/` |

Iteration C's unroll factors come from the template arguments in
`v2_streaming/radar_cnn_stream.cpp`. Iteration B's come from the module names in
its `csynth.rpt`.
