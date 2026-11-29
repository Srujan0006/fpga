# Streaming accelerator

## Top functions

| Top | Scope | Script | Solution |
|---|---|---|---|
| `radar_cnn_stream_stem` | input reader + stem | `run_hls_stream.tcl` | `solution1` |
| `radar_cnn_stream_dw1` | stem + DW1 | `run_hls_dw1.tcl` | `solution2_dw1` |
| `radar_cnn_stream_full` | complete network | `run_hls_full.tcl` | `solution3_full` |

## Pipeline (`radar_cnn_stream_full`)

```text
DDR → read_input → stem 3×3 (1→16)                         100×100
    → DW1 3×3 (16, 8 lanes) → PW1 1×1 (16→32, 8×8 tile)   100×100 → maxpool → 50×50
    → DW2 3×3 (32, 4 lanes) → PW2 1×1 (32→64, 8×8 tile)    50×50  → maxpool → 25×25
    → DW3 3×3 (64, 2 lanes) → PW3 1×1 (64→96, 8×8 tile)    25×25  → maxpool → 12×12
    → DW4 3×3 (96, 2 lanes) → PW4 1×1 (96→128, 8×4 tile)   12×12
    → global average pool → classifier 1×1 (128→4, 8×2 tile, no ReLU) → DDR
```

All stages run in one `#pragma HLS DATAFLOW` region and are connected by
`hls::stream<Pixel<C>>` FIFOs. Each token is one pixel's channel vector.

## Layer templates (`stream_layers.h`)

- `depthwise_conv_stream<C, H, W, UF>`: 3×3, stride 1, zero padding. It keeps
  a two-row line buffer bound to LUTRAM and runs one flattened
  (row, column, channel-block) loop at II=1 with `UF` channels per cycle.
- `pointwise_conv_stream<CIN, COUT, TOKENS, UF_IN, UF_OUT, RELU>`: one flat loop
  over `UF_OUT × UF_IN` weight tiles at II=1, accumulating from the bias in
  ascending input-channel order. It is also used for the classifier.
- `maxpool_stream<C, H, W>`: 2×2 stride 2. An odd trailing row or column is
  read but not used.
- `gap_stream<C, TOKENS, UF>`: running sums divided by `TOKENS`.

## Interfaces and storage (`radar_cnn_stream.cpp`)

- `input`: `m_axi` bundle `gmem0`, `max_widen_bitwidth=128`. `logits`: `m_axi`
  bundle `gmem1`. Control: `s_axilite` bundle `control`.
- Every inter-stage stream is bound to SRL FIFOs: depth 64 for `input_pixels`,
  4 for most stages, and 2 for `pw4`, `gap` and `logits`.
- Weights are compile-time constants in `weights.h`, partitioned cyclically to
  match each stage's unroll factor. The source comments say URAM is not used
  because it cannot be initialized from the bitstream.

## Host check

```bash
g++ -std=c++17 -O2 -DRADAR_CNN_SOFTWARE_FLOAT -Wno-unknown-pragmas -o tb_stream tb_stream.cpp radar_cnn_stream.cpp
./tb_stream ../golden/input_samples.txt ../reports/fixed_point_validation/pytorch_reference.csv
```

Reports for this design are in `../reports/optimized_vitis2022_2/`.
