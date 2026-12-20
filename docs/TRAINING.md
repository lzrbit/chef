# Running the policy experiments

These instructions regenerate data, adapters and rollouts. For a CPU review of the reported numbers, use the evaluation instructions in the [repository README](../README.md). A new run can change the repair trajectories, probe rankings and final results. Keep generated files separate from the archived evidence.

## Environment

Use Linux, Bash, Python 3.12, a CUDA 12.8 compatible NVIDIA driver, EGL, FFmpeg and `uv`. The study used A100 GPUs. The examples run jobs sequentially on GPU 0. Allow substantial local storage for trajectories, video, probe arrays, training runs and full merged checkpoints. The merge runs on CPU and uses roughly 15 GB of host memory.

Run from the repository root. Use a dedicated, absolute data path containing letters, digits, periods, slashes, dashes and underscores. The generated job lists contain local shell commands.

```bash
export DATA_ROOT="$PWD/data"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
export JL2=1
source env.sh
bash scripts/setup/install_env.sh
source .venv/bin/activate
bash scripts/pilot/prepare.sh init
P="$DATA_ROOT/outputs/pilot"
V="$DATA_ROOT/checkpoints/pretrained/pi05_libero_finetuned_v044"
```

The installer uses a local Python device enumerator for the two EGL probe dependencies, as in the study. The training hook checks the LeRobot 0.6.1 source of the forward and optimizer calls. If the source check fails, inspect the package versions before attempting training.

## External assets

Obtain the following resources under their respective terms. Checkpoint weights, simulator assets and demonstration videos are external to the package.

| Resource | Expected location or setup |
|---|---|
| LeRobot `lerobot/pi05_libero_finetuned_v044` | Put the full checkpoint, including both processors and normalization statistics, in `$V`. |
| PaliGemma tokenizer | Cache `google/paligemma-3b-pt-224` with the Transformers tokenizer API in the active environment. Access may require accepting the provider's terms. |
| LIBERO assets | Supply a directory containing the original meshes and textures from `lerobot/libero-assets`. Use the command below to copy it, correct fully opaque RGBA textures, and configure hf-libero. |
| `zhouxueyang/LIBERO-Pro` dataset | Place its `bddl_files/` and `init_files/` under `$DATA_ROOT/third_party/LIBERO-PRO-data/`. Each must contain the three swap suites. |
| OpenVLA LIBERO RLDS demonstrations | Put the TFRecord shards in `$DATA_ROOT/datasets/rlds/<suite>_no_noops/1.0.0/` for `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`. The converter writes one LeRobot v3 dataset in that order. |

```bash
python -c 'from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")'
bash scripts/setup/configure_libero.sh "$DATA_ROOT/third_party/libero-assets"
python scripts/data/convert_libero_rlds.py --src "$DATA_ROOT/datasets/rlds" \
    --out "$DATA_ROOT/datasets/libero_lerobot"
python -m pytest -q -m 'not gpu'
python -m pytest -q -m gpu tests/test_libero_env.py
python scripts/pilot/screen.py --ckpt "$V" --pairs libero_spatial:0 \
    --seeds 0 --tag v044 --no-archive --out "$DATA_ROOT/smoke"
```

The FM builder checks the four demonstration counts against 432, 454, 428 and 379. Altering video decoding or the order of episodes can change the probe fingerprint.

## Repair, replay and mixtures

```bash
bash scripts/pilot/prepare.sh layouts
bash scripts/pilot/prepare.sh replay
bash scripts/pilot/prepare.sh collect
bash scripts/pilot/prepare.sh datasets
```

The layout generator widens the movable regions by 0.08 m on each side and verifies the resulting states through the evaluation environment. The first 100 usable training layouts come from groups starting at seeds 1000, 1050 and 1100. The 60 development layouts come from `dev` and `test0`, starting at 1150 and 1200. The main test uses `itest2` and `itest3` (1600–1699). S1 uses `itest4` and `itest5` (1700–1799). The recorded main test counts were 82, 74 and 94. To regenerate the earlier study's additional groups, run `ITEST_GROUPS="itest0:1500 itest1:1550" bash scripts/cl/make_itest.sh`.

The collector resets two repair branches and a student branch to the same simulator snapshot. It saves the actions from intervention to the episode end. Only successes enter the training set. The two version-3 programs in `src/aprpt/programs/retarget.py` can close and lift during a grasp correction, and lower and release during a placement correction. `guided3` initiates the carry earlier. These actions matter when interpreting the repair demonstrations.

The original program selections are in `configs/training/`. In Spatial, Goal and Object order the primary programs were `guided3`, `guided3` and `retarget3`. To recompute the wins on newly collected branches, run `python scripts/pilot/round3.py primary --root "$P/round3"` and repeat with `"$P/supp_s1"` before building datasets. This updates the working configurations. S1 always uses `guided3` for Spatial 7.

Each plain dataset targets 3,000 repair frames. Whole episodes can overshoot the target. The replay variant adds approximately 750 frames from successful base rollouts and records the episode choices. Spatial 7 uses the same replay suites as Spatial 0 with its own exclusions. In S2 the Goal replay pool retains the same overlap with an Object retention task as in the original data. The `mixF` builder alternates successful branches across layouts to target half the frames from each program.

Before training, check each `pilot_summary.json` for availability, frame counts and selected replay tasks. The plain and replay datasets are in `$P/round3/datasets`, the mixtures in `$P/round3x/mix/datasets`, and supplementary datasets in `$P/supp_s1/datasets`. Spatial 7's plain dataset is under `round3`. If a build stops before writing a summary, move its incomplete directory aside before retrying.

## Flow-matching reference and main study

```bash
python scripts/probes/retention_fm_loss.py probe-set
bash scripts/probes/run_fm_gpu.sh 0 full
bash scripts/jl/study.sh setup
bash scripts/jl/study.sh round1
bash scripts/jl/study.sh round2
bash scripts/jl/study.sh final
```

By default these stages use recorded proposals and final choices, preserving the original selections even if fresh measurements differ. To run the agent again, use a new data root and pass `--live-model MODEL` to each study stage as described in the [search instructions](SEARCH.md).

After all main-study evaluations finish and the test results can be opened, run the following analysis. A new cutoff includes the fresh completion markers.

```bash
touch "$P/jl2_full/UNBLIND"
python scripts/jl/analyze_jl.py --cutoff "$(date -d '+1 minute' '+%F %H:%M')"
```

The FM launcher checks source hashes and runs both GPU parity tests before creating the reference losses. The 12-task reference includes tiers (a) through (d). Selection uses only (b) and (c), with eight fixed frames per eligible demonstration and common noise and flow time. Newly generated references and archived adapter measurements must stay separate.

A standalone masked SFT run on the first task can also be started with the following command. This writes a separate run outside the search ledger.

```bash
APRPT_LEARNER='{"learner":"cl.combo","cfg":{"lam":0.0,"tau0":null},"program":"guided3"}' \
  LR=1e-4 bash scripts/agent/train_cfg.sh \
  "$P/round3/datasets/libero_spatial_swap_0/guided3" "$DATA_ROOT/example" 938 1000
```

The default step count is the ceiling of five passes over 3,000 target frames plus actual replay frames, divided by batch size 16, with a minimum of 200. The step multiplier applies after that calculation. The original replay schedules were 1,185, 1,195 and 1,222 steps. The reference for the velocity anchor is the same policy with its adapter disabled. RETAIN scales LoRA B after training. The optional `build_px.py` helper requires external takeover data and is outside the paper's reported ablations.

## Transfer study (S1)

Start after the main reference and datasets are ready. Run the fixed probes, record the best fixed arm, and finish the evaluation lists before opening the test results. Use a fresh cutoff for new runs. The analysis defaults to the historical cutoff.

```bash
python scripts/supp/s1_jobs.py setup
bash -e "$P/s1probe/jobs_probe.txt"
bash scripts/cl/fm_probe.sh 0 "$P/s1probe/logs" "$P/s1probe"
python scripts/supp/s1_jobs.py pick
bash -e "$P/s1_full/jobs_final.txt"
bash -e "$P/s1_full/jobs_best.txt"
touch "$P/s1_full/UNBLIND"
python scripts/supp/analyze_s1.py --cutoff "$(date -d '+1 minute' '+%F %H:%M')"
```

The released S1 FM wrapper reconstructs the adapter-to-demonstration mapping observed in the archived sample keys. Object 2 used Object 0 as the extra tier (a) task in the fixed probe bank. A temporary input view also includes Spatial 0 to complete the bank's 12-task union. The actual S1 evaluation plan and the (b,c) selection tiers are unchanged. The original probe source and its hash are preserved.

## Sequential study (S2)

Run after `$P/jl2_full/ablation.json` records all three modal selections. The full list has 36 stages and one base evaluation. Order A is Spatial, Goal, Object. Order B is Object, Spatial, Goal. Each stage trains a fresh adapter on the previous merged policy, which also serves as the anchor and interpolation reference. This release retains intermediate merges, so allow disk space for 24 full checkpoints.

```bash
python scripts/supp/s2_jobs.py
bash -e "$P/supp_s2/jobs_s2.txt"
touch "$P/supp_s2/UNBLIND"
python scripts/supp/analyze_s2.py
```

The final analyses write `analysis_s1.json` and `analysis_s2.json` in their respective run directories. Only create a run's `UNBLIND` marker after every required evaluation finishes. Use a clean data root for any changed configuration or rerun with a different stack.
