# Quantization artifacts

These files are for `Radar2DCNN`, not `RadarDSCNN2D`.

- Quantized model: `outputs/real/vai_quant_dpu_stride32/Radar2DCNN_int.xmodel`
- Quantizer configuration: `outputs/real/vai_quant_dpu_stride32/quant_info.json`
- Bias correction: `outputs/real/vai_quant_dpu_stride32/bias_corr.pth`
- Compiled KV260 model: `outputs/real/compiled_kv260_dpu/radar_2dcnn.xmodel`
- Compile target: `DPUCZDX8G_ISA1_B4096`
- Subgraph partition: `outputs/evidence/xmodel_subgraph_mapping.txt`
