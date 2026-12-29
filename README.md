# VPRED_Video_PredRNNv2

**PAI-SG Phase 11 `PredRNNv2` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| PredRNNv2 | `prediction.world_dynamics` | self_supervised (future frames are the target) | from_scratch, S budget | pass | 0.686 | 5 / 5 |

## Method

Spatiotemporal LSTM with zigzag memory and memory-decoupling loss.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wang et al., PredRNN: A recurrent neural network for spatiotemporal predictive learning, TPAMI 2023

## Results

Data: Moving-FL36: two FashionLetters36 object crops moving with constant velocity and bouncing, 64x64 grey, observe 5 frames, predict 5; 512 fixed test sequences.

Value: skill = 1 - MSE / MSE of repeating the last observed frame (higher is better, 0 = no gain).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `vp_predrnnv2` | 0.686 | 0.000 | 0.000 | 2.525 -> 1.105 | pass |
| 778 | `vp_predrnnv2_s778` | 0.736 | 0.000 | 0.000 | 2.385 -> 0.989 | pass |
| 779 | `vp_predrnnv2_s779` | 0.670 | 0.000 | 0.000 | 2.396 -> 1.191 | pass |
| 780 | `vp_predrnnv2_s780` | 0.752 | 0.000 | 0.000 | 2.357 -> 0.939 | pass |
| 781 | `vp_predrnnv2_s781` | 0.714 | 0.000 | 0.000 | 2.362 -> 1.020 | pass |

All 5 finished seeds: mean 0.711, range 0.670 - 0.752 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 4410384 |
| bs | 32 |
| eval_mse_model | 0.012 |
| eval_mse_copy_last | 0.0381 |
| eval_mse_per_step | [0.008, 0.0104, 0.0122, 0.0138, 0.0155] |
| train_min | 25.0 |
| peak_vram_gb | 1.22 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `vp_predrnnv2_model.pth` (17.7 MB), SHA-256 `830fbce804192287fa2a5e5f67b71a18fd80a2290e208175f864a690d7fa3208`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vpred.py --model predrnnv2 --minutes 25 --name vp_predrnnv2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
