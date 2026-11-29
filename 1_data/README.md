# Data

The raw dataset is **not** included in this repository.

## Expected input

`radar_iq.npy` is a NumPy object array of shape `N × 6` (`allow_pickle=True`), with
one row per recording (see `2_preprocessing/make_recordwise_windows.py`):

- column 0: recording identifier. IDs starting with `d`/`D` are Drone; other IDs are
  mapped by keyword (for example `bird`, `human`, `cr` / `corner`), see
  `record_label()` in `2_preprocessing/make_recordwise_windows.py` and
  `src/radar2dcnn/labels.py`.
- column 1: complex IQ matrix, range bins × slow-time samples (5 range bins are used).
- other columns: metadata, not used.

Rows with fewer than 256 slow-time samples are skipped. The split manifests record
130 source rows, of which 59 are eligible
(`outputs/recordwise_topk3_stride32/split_manifest.json`).

All preprocessing entry points take `--input`. The default is
`../radar_data/radar_iq.npy`, relative to the repository root.

## Generated files (ignored by Git)

```bash
python 2_preprocessing/make_recordwise_windows.py --input ../radar_data/radar_iq.npy
```

Window archives (`*.npz`) and spectrogram caches are regenerated locally.
`real/*.label_map.json` records the class mapping used.

## Labels

```text
0 Drone   1 Bird   2 Human   3 CornerReflector
```
