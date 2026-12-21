# ENIMIA MetaDrive Neuroevolution (`evo/`)

Parallel neuroevolution on the closed-loop `autonomous_challenge` track using persistent `"spawn"` worker processes (one lightweight MetaDrive env per car, reused across generations without rebuilding).

Nothing in `world/`, `car/`, or `nn/` is modified.

## Architecture

- **Workers**: 12 persistent spawned processes (configurable via `--pop-size`). Lightweight MetaDrive config: `map_region_size=512`, `show_terrain=False`, `show_skybox=False`, `msaa_samples=0`.
- **Camera**: Offscreen `EvoRGBCamera` (`64x64`, top 16 rows cropped → `64x48` grayscale) with unlit road & lane-line overlay built from `road_network` (MetaDrive 0.5.0 only draws road/lines inside its terrain shader). Shared `stretch_contrast()` normalization is applied inside `extract_obs()`.
- **Network** (`evo/network.py`): Pure-NumPy strided CNN (`1x48x64`) + `43` vector inputs (`36` lidar, `3` IMU, `2` encoders, `2` GPS) → `16` hidden → `3` outputs (`steering`, `target_speed`, `brake`). **4,441 weights** total.
- **Control**: Speed capped at `20 km/h` in `evo/env.py` (`action_to_metadrive()`).
- **Evolution**: Elitism = `1`, log-uniform per-child Gaussian mutation (`sigma_min..sigma_max`), `sigma_max` decay on stalls. Stage 1 fitness is route distance travelled (`m`).
- **Live Viewer** (`evo/viewer/`): Browser dashboard reusing the `nn/visualizer/` WebSocket hub and non-blocking latest-only publisher. Sends track geometry once, weights only when the best genome changes, and camera/CNN activations for the **leader only**.

## Commands

Run all commands from `enimia_metadrive/`.

### 1. Parallel Worker Speed Test
```powershell
python -m evo.speed_test --workers 4 8 12 16 --steps 300 --out evo/speed_test_results.txt
```

### 2. Camera Check (8 frames along the track, raw & contrast-stretched, 8× upscaled)
```powershell
python -m evo.camera_check
```
Saves `cam_check_0.png` .. `cam_check_7.png` (and `_stretched.png` copies) to `evo/runs/camera_check/`.

### 3. Live Training + Browser Viewer
```powershell
python -m evo.run_live --pop-size 12 --generations 50
```
Open the printed URL (default: `http://127.0.0.1:8766`).

Controls in the browser:
- **PAUSE / RESUME**
- **Slow slider** (`0..200 ms` per step)
- **NET: ON / OFF** (hides live network canvas to save CPU)
- **Hist Gen slider** (scrub score-vs-generation plot)

### 4. Headless Training (no viewer) & Resume
```powershell
python -m evo.run_live --no-viewer --pop-size 12 --generations 50 --out-dir evo/runs/exp1
python -m evo.run_live --no-viewer --resume evo/runs/exp1/best_checkpoint.npz --generations 50 --out-dir evo/runs/exp1
```
(Or directly via `python -m evo.train`.)

### 5. Unit Tests
```powershell
python -m unittest discover -s evo/tests -p "test_*.py" -v
```

## Note on Git
Do **not** commit `evo/runs/`, `history.csv`, checkpoints (`*.npz`), or sample images (`*.png`).
