# Quantized models

- Source: `models/pipeline-20261203/showcase/best.pt`
- Action error: largest absolute difference from the original's command (each axis in [-1, 1]) over 34,560 drone states
- Latency: one 8-drone team step on this CPU with 4 PyTorch thread(s)
- Flight check: 18 scenarios x 20 seeds (1000..1019); verdict = the three acceptance checks

| Variant | Size | vs checkpoint | Mean / max action error | ms per step | Compute | Failures | Recovered within 5 s | Slot RMSE m | Min obstacle clearance m | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 9860 KB | 100.0% | 0.00000 / 0.0000 | 1.90 | float32 | 7/360 | 263/267 | 0.172 | -0.004 | 2/3 checks |
| fp32 | 1643 KB | 16.7% | 0.00000 / 0.0000 | 2.10 | float32 | 7/360 | 263/267 | 0.172 | -0.004 | 2/3 checks |
| fp16 | 828 KB | 8.4% | 0.00010 / 0.0016 | 2.04 | float32 | 2/360 | 264/266 | 0.172 | -0.008 | 2/3 checks |
| int8 | 443 KB | 4.5% | 0.00281 / 0.0431 | 1.92 | float32 | 5/360 | 265/267 | 0.173 | -0.002 | 2/3 checks |
| int8-dynamic | 443 KB | 4.5% | 0.01074 / 0.3559 | 3.04 | int8 kernels (onednn) | 3/360 | 265/267 | 0.173 | -0.005 | 2/3 checks |

Use a variant like any checkpoint: `python -m swarmflow view --checkpoint <variant>/model.pt` or `python -m swarmflow eval --policy learned --checkpoint <variant>/model.pt`.
