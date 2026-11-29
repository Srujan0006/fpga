# FPGA-Based Radar Target Classification on Kria KV260

**Drone / Bird / Human / Corner Reflector classification from micro-Doppler spectrograms, using a depthwise-separable 2D CNN implemented as a streaming Vitis HLS accelerator on the Zynq UltraScale+ K26**

![Python](https://img.shields.io/badge/Python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DS--CNN_24.6k_params-ee4c2c)
![Vitis HLS](https://img.shields.io/badge/Vitis_HLS-2022.2-green)
![Kria](https://img.shields.io/badge/Kria_KV260-xck26--sfvc784--2LV--c-orange)
![CV](https://img.shields.io/badge/5--fold_accuracy-80.6%25-brightgreen)
![Cosim](https://img.shields.io/badge/C%2FRTL_cosim-Pass-brightgreen)

<p align="center">
  <img src="results/spectrograms.png" width="90%"/>
  <br>
  <em>One 100×100 input spectrogram per class, taken from the HLS golden test samples</em>
</p>

---

## Overview

Rotating propellers, wing beats, limb motion and a static reflector each leave a
different time-varying Doppler pattern in the radar return. This project turns
each radar recording into 100×100 micro-Doppler spectrograms, classifies them
with a compact 2D CNN, and runs that CNN as a custom fixed-point accelerator in
the programmable logic of an AMD Kria KV260.

The repository covers the whole chain:

- preprocessing and a **recording-disjoint** train / validation / test split
- training and grouped 5-fold cross-validation in PyTorch
- a Vitis AI DPU flow (for an earlier, simpler model)
- a streaming Vitis HLS accelerator, verified on the host and in C/RTL co-simulation
- two integrated Vivado systems with routed timing reports and XSA files
- a bare-metal Cortex-A53 test application with the generated HLS driver

## The Dataset

The data comes from the KTH radar dataset
*"Radar measurements on drones, birds and humans with a 77GHz FMCW sensor"*
([Zenodo, DOI 10.5281/zenodo.5845259](https://doi.org/10.5281/zenodo.5845259), CC BY 4.0).
It was recorded with a 77 GHz FMCW radar with a mechanically scanning antenna.

In this project the data is loaded as an object array with one row per
recording. Each row has an identifier and a complex IQ matrix of 5 range bins ×
slow-time samples. The split manifests record **130 recordings**, of which
**59** are long enough for at least one 256-sample window. Identifiers are mapped to
four super-classes: **Drone, Bird, Human, Corner Reflector**. The raw data is not
included in this repository.

## Challenge 1: Overlapping Windows Leak Between Splits

Windows are cut 32 samples apart from 256-sample segments, so neighbouring windows
from one recording overlap by 87.5 %. If windows are split without grouping by
recording, near-identical windows end up in both train and test.

<p align="center">
  <img src="results/split_comparison.png" width="80%"/>
</p>

| Split | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Window-level | Radar2DCNN | 96.93 % | 92.54 % |
| Row-disjoint (row index mod 3) | Radar2DCNN | 43.74 % | 52.79 % |
| Grouped single split | RadarDSCNN2D | 94.01 % | 64.03 % |
| **Grouped 5-fold (mean)** | **RadarDSCNN2D** | **80.57 %** | **66.45 %** |

All later results group by `source_row_index`, so every window of a recording
stays in one partition. Overlap is checked in code and is 0 in every split and fold.

## Challenge 2: Fitting the K26

The first HLS version computes each layer's full feature map before starting the
next. The stem alone outputs 16 × 100 × 100 values.

<p align="center">
  <img src="results/hls_builds.png" width="85%"/>
</p>

| Build | BRAM_18K (C-synth) | DSP (C-synth) | Latency | Outcome |
|---|---:|---:|---|---|
| Frame-buffered | 1,625 (564 %) | 817 | 1,156,505 cycles (C-synth) | does not fit |
| Streaming baseline | 57 | 1,174 | 224,411 cycles (co-sim) | integrated, WNS +0.068 ns |
| Streaming optimized | 60 | 1,018 | 112,020 cycles (co-sim) | integrated, WNS +1.149 ns |

The streaming design runs all layers at once in one `DATAFLOW` region and passes
one pixel at a time through FIFOs. Only the depthwise stages keep line buffers (two
rows each). The optimized build keeps the same structure and changes the unroll
factors: pointwise tiles go from 8×4 to 8×8 and depthwise lanes from 16/8/8/8 to 8/4/2/2.

## System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    Zynq UltraScale+ (K26 SOM)                    │
│                                                                  │
│  ┌──────────────────────────┐        ┌────────────────────────┐  │
│  │  PS (Cortex-A53)         │        │  PL: radar_cnn_stream  │  │
│  │                          │ HPM0   │  _full (DATAFLOW)      │  │
│  │  • write 10,000 Q6.10    │──────► │  read_input            │  │
│  │    inputs to DDR         │AXI-Lite│  stem 3×3 1→16         │  │
│  │  • set buffer pointers   │ 0xA000 │  4 × (DW 3×3 → PW 1×1  │  │
│  │  • start, poll done      │  _0000 │       → maxpool ×3)    │  │
│  │  • read 4 logits         │        │  GAP → 1×1 conv 128→4  │  │
│  │                          │ ◄───── │  write_logits          │  │
│  └──────────────────────────┘  HPC0  └────────────────────────┘  │
│               │                (gmem0 in, gmem1 out)             │
│              DDR                       interrupt → pl_ps_irq0    │
└──────────────────────────────────────────────────────────────────┘
                     pl_clk0 = 99.999 MHz
```

**One inference:**
1. The host converts a 100×100 spectrogram to `int16` Q6.10 and writes it to DDR.
2. The host writes the input and output addresses to `s_axi_control` (offsets `0x10`, `0x1C`).
3. The host sets `ap_start` (offset `0x00`).
4. `m_axi_gmem0` reads the input in 128-bit bursts, and the DATAFLOW pipeline computes the 4 logits.
5. `m_axi_gmem1` writes the logits to DDR. The host polls `ap_done` (or takes the interrupt) and takes the argmax.

## Preprocessing

From each 256-sample window of 5 range bins (`src/radar2dcnn/spectrogram.py`):

| Step | Setting |
|---|---|
| Range-bin selection | top 3 bins by mean power |
| Per bin | remove DC → STFT (Hann 64, overlap 56, 128-point FFT, two-sided) → fftshift → power in dB |
| Image | bilinear resize to 100×100, min-max normalize to [0, 1] |
| Combine | average of the three images |

## The Model: RadarDSCNN2D

| Stage | Operation | Output | Params |
|---|---|---|---:|
| Stem | Conv 3×3, 1→16, BN, ReLU | 16×100×100 | 176 |
| Block 1 | DW 3×3 + PW 1×1, 16→32, MaxPool | 32×50×50 | 752 |
| Block 2 | DW 3×3 + PW 1×1, 32→64, MaxPool | 64×25×25 | 2,528 |
| Block 3 | DW 3×3 + PW 1×1, 64→96, MaxPool | 96×12×12 | 7,040 |
| Block 4 | DW 3×3 + PW 1×1, 96→128 | 128×12×12 | 13,600 |
| Head | Global average pool → Conv 1×1, 128→4 | 4 logits | 516 |
| **Total** | | | **24,612** |

Training (`outputs/final_model/train_config.json`): AdamW (lr 1e-3, weight decay 1e-4),
batch 32, ReduceLROnPlateau, early stopping on validation macro-F1, capped class
weights (max 8), training-only augmentation (amplitude scaling, noise, circular
time/Doppler shifts, time/frequency masks, crop-and-resize).

## HLS Implementation

- **Types:** `ap_fixed<16,6>` (Q6.10) activations and weights, `ap_fixed<32,12>` accumulators
- **Weights:** BatchNorm folded into compile-time constants (`weights.h`, generated by `tools/export_weights_to_hls.py`)
- **Depthwise stages:** one flattened (row, column, channel-block) pipeline at II=1, with LUTRAM line buffers
- **Pointwise stages:** a flat pipelined loop over `UF_OUT × UF_IN` weight tiles, accumulating from the bias in ascending channel order
- **FIFOs:** every inter-stage stream bound to SRL (depth 64 for the input stream, 4 for most stages, 2 for the widest)
- **Host check:** `-DRADAR_CNN_SOFTWARE_FLOAT` builds the same source with `float` for g++

### Resource Utilization (integrated system, optimized build)

<p align="center">
  <img src="results/vivado_resources.png" width="70%"/>
</p>

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| LUT | 98,707 | 117,120 | 84.28 % |
| FF | 69,227 | 234,240 | 29.55 % |
| BRAM tile | 57.5 | 144 | 39.93 % |
| DSP | 599 | 1,248 | 48.00 % |
| URAM | 0 | 64 | 0 % |

Timing: setup WNS +1.149 ns and hold WHS +0.010 ns at 99.999 MHz. Vivado power estimate: 3.712 W.

## Results

<p align="center">
  <img src="results/cv_folds.png" width="62%"/>
  <img src="results/confusion_cv.png" width="36%"/>
</p>

**Grouped 5-fold cross-validation, recording-disjoint**

| Fold | Window acc | Window macro-F1 | Recording acc | Recording macro-F1 |
|---|---:|---:|---:|---:|
| 1 | 84.93 % | 75.39 % | 91.67 % | 73.53 % |
| 2 | 81.47 % | 62.65 % | 75.00 % | 62.25 % |
| 3 | 79.96 % | 65.82 % | 91.67 % | 73.53 % |
| 4 | 76.74 % | 62.32 % | 75.00 % | 60.90 % |
| 5 | 79.78 % | 66.07 % | 100.0 % | 100.0 % |
| **Mean ± std** | **80.57 ± 2.98** | **66.45 ± 5.29** | **86.67 ± 11.18** | **74.04 ± 15.70** |

**Per class (window level, 5 test folds summed)**

| Class | Recall | Test windows |
|---|---:|---:|
| Drone | 84 % | 1,529 |
| Bird | 49 % | 84 |
| Human | 54 % | 117 |
| Corner Reflector | 100 % | 12 |

**Accelerator timing:** 112,020 co-simulated cycles at 99.999 MHz ≈ **1.12 ms per
frame**. This is accelerator-only. No measurement from a physical board is included.

**Numerical checks**
- Streaming kernel vs frame-buffered reference (host float): max error 0 at every stage
- Streaming kernel vs stored PyTorch logits on 8 golden samples: max error 4.29e-6, same prediction as PyTorch on 8/8
- C/RTL co-simulation: Pass for both streaming builds

## Repository Structure

```
├── README.md
├── 1_data/                      # dataset format notes, label maps (no raw data)
├── 2_preprocessing/
│   ├── make_recordwise_windows.py         # windows + recording-disjoint split + spectrograms
│   └── build_recordwise_spectrogram_cache.py
├── 3_training/
│   ├── train_recordwise.py                # train RadarDSCNN2D / Radar2DCNN
│   └── cross_validate_recordwise.py       # grouped k-fold cross-validation
├── 4_evaluation/                # evaluation, split/imbalance comparisons, ONNX check
├── 5_quantization/              # Vitis AI quantization + DPU compile scripts
├── 6_hardware/
│   ├── hls/radar_cnn_hls_accel/
│   │   ├── v1_frame_buffered/             # frame-buffered reference (does not fit)
│   │   ├── v2_streaming/                  # streaming DATAFLOW accelerator + testbench
│   │   ├── reports/                       # csynth / cosim / place-and-route reports
│   │   ├── golden/                        # 8 golden spectrograms + PyTorch logits
│   │   └── tools/                         # weight exporter, PyTorch-vs-HLS checks
│   └── vivado/
│       ├── baseline_100mhz/               # block design, routed reports, XSA
│       └── optimized/                     # block design, routed reports, XSA
├── 7_deployment/kv260_baremetal/  # Cortex-A53 test app + generated HLS driver
├── src/radar2dcnn/              # shared library: model, spectrogram, dataset, metrics
├── scripts/                     # ONNX export, demos, make_readme_figures.py
├── tests/                       # pytest unit tests
├── outputs/                     # metrics, final checkpoint, ONNX, DPU xmodels
├── results/                     # README figures (generated from repo files)
└── docs/                        # architecture, training, hardware, deployment, results
```

## How to Reproduce

### Prerequisites
- Python 3 (tested with 3.12) and the packages in `requirements_host.txt`
- `g++` for the host HLS check
- Vitis HLS / Vivado 2022.2 (optimized build; the baseline build used 2025.1)
- Vitis AI 3.5 (PyTorch) for the DPU flow

### Step 1: Install and test
```bash
pip install -r requirements_host.txt
python -m pytest
```

### Step 2: Preprocess (download the dataset first)
```bash
python 2_preprocessing/make_recordwise_windows.py --input <path/to/radar_iq.npy> \
       --range-mode topk_energy_mean --top-k 3 --stride 32 --split-strategy grouped_stratified
```

### Step 3: Train, evaluate, cross-validate
```bash
python 3_training/train_recordwise.py --model radar_dscnn2d --augmentation \
       --imbalance-strategy capped --max-class-weight 8
python 4_evaluation/eval_recordwise.py
python 3_training/cross_validate_recordwise.py --cache-root outputs/recordwise
```

### Step 4: Export weights and check the HLS kernel on the host
```bash
python 6_hardware/hls/radar_cnn_hls_accel/tools/export_weights_to_hls.py \
       --checkpoint outputs/final_model/radar_dscnn2d_topk3_capped8_best.pth \
       --output 6_hardware/hls/radar_cnn_hls_accel/v2_streaming/weights.h
cd 6_hardware/hls/radar_cnn_hls_accel/v2_streaming
g++ -std=c++17 -O2 -DRADAR_CNN_SOFTWARE_FLOAT -Wno-unknown-pragmas -o tb_stream tb_stream.cpp radar_cnn_stream.cpp
./tb_stream ../golden/input_samples.txt ../reports/fixed_point_validation/pytorch_reference.csv
# expect: ALL CHECKS PASSED (failures=0)
```

### Step 5: HLS synthesis, co-simulation and IP export
```bash
cd 6_hardware/hls/radar_cnn_hls_accel/v2_streaming
RADAR_CNN_HLS_MODE=all vitis_hls -f run_hls_full.tcl
vitis_hls -f run_export.tcl
```

### Step 6: Board
Create a standalone `psu_cortexa53_0` platform from
`6_hardware/vivado/optimized/v3_wrapper.xsa`, fill in
`7_deployment/kv260_baremetal/include/radar_driver_binding.h` from the generated
driver, then build and run the app (see [docs/deployment.md](docs/deployment.md)).

To regenerate the figures in `results/`, run `python scripts/make_readme_figures.py`.

## Lessons Learned

1. **Split by recording, not by window.** With 87.5 % window overlap, the same
   family of models scores 96.93 % on a window-level split and 43.74 % on a
   row-disjoint one.
2. **Memory, not arithmetic, decided feasibility.** The frame-buffered design
   needs 564 % of the BRAM because it stores feature maps. Streaming with line
   buffers brings it to about 20 %.
3. **Wide FIFOs belong in shift registers.** Tokens of up to 2,048 bits make
   BRAM-based FIFOs expensive whatever their depth, so every stream is bound to SRL.
4. **Parallelism goes where the bottleneck is.** Widening the pointwise tiles while
   narrowing the depthwise lanes halved co-simulated latency (224,411 → 112,020 cycles), while the DSP estimate
   fell from 1,174 to 1,018.
5. **A float build of the HLS source catches bugs early.** Because the operation
   order is fixed, each stage can be compared exactly with the reference on a laptop.

## Limitations and Future Work

- The DPU artifacts in `outputs/real/` come from the earlier `Radar2DCNN`, not
  from `RadarDSCNN2D`. Compiling the DS-CNN for the DPU would allow a like-for-like comparison.
- `radar_driver_binding.h` must be filled in before the board app builds. Running
  it on hardware would give real latency and power figures.
- Bird, Human and Corner Reflector have few recordings, which shows in the
  fold-to-fold spread. More independent recordings would tighten these estimates.
- The standalone IP routes at 7.021 ns against a 6.667 ns HLS target.

## References

- A. Karlsson, *Radar measurements on drones, birds and humans with a 77GHz FMCW sensor*, KTH, Zenodo, v2.0, 2021. [DOI: 10.5281/zenodo.5845259](https://doi.org/10.5281/zenodo.5845259)
- A. Karlsson, M. Jansson and M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural Networks," *2022 IEEE Radar Conference*.

More detail: [architecture](docs/architecture.md) · [training](docs/training.md) ·
[hardware](docs/hardware.md) · [deployment](docs/deployment.md) ·
[results](docs/results.md) · [design iterations](docs/design_iterations.md)
