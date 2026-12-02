# Quantized models

- Source: `models/showcase/best.pt`
- Action error: largest absolute difference from the original's command (each axis in [-1, 1]) over 34,560 drone states
- Latency: one 8-drone team step on this CPU with 4 PyTorch thread(s)
- Flight check: 18 scenarios x 20 seeds (1000..1019); verdict = the three acceptance checks

| Variant | Size | vs checkpoint | Mean / max action error | ms per step | Compute | Failures | Recovered within 5 s | Slot RMSE m | Min obstacle clearance m | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 9856 KB | 100.0% | 0.00000 / 0.0000 | 2.01 | float32 | 3/360 | 263/266 | 0.326 | -0.000 | 2/3 checks |
| fp32 | 1643 KB | 16.7% | 0.00000 / 0.0000 | 2.01 | float32 | 3/360 | 263/266 | 0.326 | -0.000 | 2/3 checks |
| fp16 | 828 KB | 8.4% | 0.00010 / 0.0007 | 1.98 | float32 | 4/360 | 262/266 | 0.327 | -0.024 | 2/3 checks |
| int8 | 442 KB | 4.5% | 0.00177 / 0.0226 | 1.95 | float32 | 4/360 | 259/267 | 0.321 | -0.056 | 2/3 checks |
| int8-dynamic | 442 KB | 4.5% | 0.00355 / 0.2038 | 2.99 | int8 kernels (onednn) | 5/360 | 262/266 | 0.325 | -0.038 | 2/3 checks |

Use a variant like any checkpoint: `python -m swarmflow view --checkpoint <variant>/model.pt` or `python -m swarmflow eval --policy learned --checkpoint <variant>/model.pt`.
