# Test Plan – ECEN 4273 Project 2: CAPTCHA Image Recognition

**Authors:** Group 2 (Zane Francis, Erica Saenz, Aek Nithianandan)

This document describes how the project is tested: the automated unit and integration tests in `Unit-Tests/`, the manual system tests run on the real dataset, and the pass criteria for each.

---

## 1. Scope

| In scope | Out of scope |
|----------|--------------|
| CAPTCHA environment: challenge generation and grading (`Library/captcha_env.py`) | Live CAPTCHA services. The project never connects to a real website |
| Tile sources: synthetic and image-folder tiles (`Library/tile_sources.py`) | Building the COCO dataset (`prepare_dataset.py`), which is checked by hand when it is run |
| Datasets and labels (`Library/dataset.py`) | Accuracy on images outside the COCO-derived test split |
| Model, checkpoints, and training loop (`Library/model.py`, `Library/train.py`) | GPU-specific behavior beyond device and bf16 selection |
| Solvers and benchmark (`Library/solvers.py`, `Library/benchmark.py`) | |
| GUI (`Library/gui.py`) and command line (`main.py`) | |

---

## 2. Test Environment

| Item | Details |
|------|---------|
| Framework | pytest 9.2 (`pytest.ini` sets `pythonpath = .` and `testpaths = Unit-Tests`) |
| Python | 3.10+ (developed and run on 3.13) |
| OS | Windows 11. Linux and macOS are expected to work, but tkinter may need a separate package |
| Hardware | CPU only. No test needs a GPU, a network connection, or the ImageNet weights |
| Data | Tests build their own data: synthetic tiles, or tiny image folders and checkpoints in pytest's `tmp_path`. `Image-Data/` is not needed |

### Running the tests

From the repository root:

```bash
python -m pytest Unit-Tests
```

On Windows, if the GUI tests fail with a `TclError` (`Can't find a usable init.tcl`), run with `--capture=sys`. If pytest cannot write its temp folder, add `--basetemp=.pytest_cache/tmp`:

```bash
python -m pytest Unit-Tests --capture=sys --basetemp=.pytest_cache/tmp
```

---

### Continuous integration

GitHub Actions (`.github/workflows/ci.yml`) runs the full suite on every push and pull request, on Ubuntu with Python 3.11 and 3.13 and CPU-only PyTorch. The GUI tests run under `xvfb-run`. A pull request is not merged while its CI run is failing. When a push to `main` passes, CI also rebuilds the pdoc documentation and publishes it to GitHub Pages.

---

## 3. Test Strategy

Testing happens at three levels:

1. **Unit tests** check one function or class at a time. Its dependencies are replaced with mock tile sources, fake models with fixed outputs, or `monkeypatch`, so a failure points to one piece of code.
2. **Integration tests** run several real modules together: environment + tile source + solver + benchmark, training + model + checkpoint files, and the command line driving the whole pipeline. They use small synthetic or temporary data so they stay fast.
3. **System tests** are manual runs on the real COCO-derived dataset: training the model, benchmarking every solver on `Image-Data/test`, and playing challenges in the GUI. Their numbers are recorded in the README.

Rules followed by all automated tests:

- **Deterministic.** Every random component takes a seed, so a test gives the same result on every run. Several tests check this directly (same seed → same output).
- **Self-contained.** Tests create their own files in `tmp_path` and never touch `Image-Data/` or `checkpoints/`.
- **Fast.** The whole suite runs in under 30 seconds on a laptop CPU. Training tests use tiny models, a few synthetic samples, and one or two epochs.
- **New code gets tests.** Each new module in `Library/` gets its own tests in the same change.

---

## 4. Unit Tests

104 tests in 5 files (counting each parametrized case).

| File | Tests | Covers |
|------|-------|--------|
| `unit_test.py` | 28 | Environment, synthetic tiles, GUI, baseline solvers, benchmark |
| `test_dataset.py` | 7 | `SyntheticTileDataset` and `TileDataset` (CSV labels) |
| `test_model_solver.py` | 13 | `FolderTileSource` and `ModelSolver` |
| `test_train.py` | 49 | Training config, transforms, data loaders, optimizer, training loop, checkpoints, `train` command line |
| `test_main.py` | 7 | `main.py` command line (`play`, `bench`) |

### 4.1 CAPTCHA environment (`unit_test.py::TestCaptchaEnv`)

| Test | Checks |
|------|--------|
| `test_new_challenge` | A challenge has 9 tiles and the target class appears among them (mock tile source) |
| `test_grade` | An exact selection passes; one missed tile fails (1 false negative); one extra tile fails (1 false positive) |

### 4.2 Tile sources (`unit_test.py::TestTileSources`, `test_model_solver.py::TestFolderTileSource`)

| Test | Checks |
|------|--------|
| `test_synthetic_tile_init` | Custom and default classes and size are kept; fewer than 2 classes, duplicate classes, a non-integer size, and a negative size are rejected |
| `test_synthetic_tile_get_tile` | Returns a PIL image for a known class and rejects an unknown class |
| `test_init_reads_class_folders` | Classes default to the sorted subfolder names; every image is indexed and other files are ignored |
| `test_init_explicit_classes` | An explicit class list keeps its order and limits the classes used |
| `test_init_errors` | Missing folder, missing or empty class folder, fewer than 2 classes, and a bad size all raise |
| `test_get_tile` | Tile is RGB, the right size, from the right class folder, and records its file in `info["source"]` |
| `test_get_tile_uses_only_rng` | The same rng seed picks the same files (the source keeps no random state) |

### 4.3 Datasets (`test_dataset.py`)

| Test | Checks |
|------|--------|
| `test_synthetic_dataset_length` | The dataset has the requested number of samples |
| `test_synthetic_dataset_image_shape` | Images are 3×224×224 float tensors, as ResNet-18 expects |
| `test_synthetic_dataset_label_shape` | Labels are a float vector with one entry per class (4) |
| `test_synthetic_dataset_labels` | Each image has exactly one active class, and it is the right one |
| `test_synthetic_dataset_reproducibility` | The same index and seed give the same image and labels |
| `test_multilabel_csv` | A `labels.csv` row with several classes gives a multi-hot label vector |
| `test_background_image_csv` | A `labels.csv` row with no classes gives an all-zero label vector |

### 4.4 Solvers (`unit_test.py::TestSolver`, `test_model_solver.py::TestModelSolver`)

| Test | Checks |
|------|--------|
| `test_oracle_solver` | Returns exactly the target tiles |
| `test_random_solver` | Returns only valid tile indices (0–8) |
| `test_noisy_solver` | Returns only valid tile indices (0–8) |
| `test_make_solver` | Builds each solver by name and rejects unknown names |
| `test_selects_by_target_probability` | A fake model confident in "bus" selects every tile for a bus challenge and none for a hydrant challenge, without reading the answer |
| `test_thresholds` | A probability of exactly 0.5 passes the default threshold; a checkpoint threshold raises the bar; an explicit one overrides it |
| `test_tile_probabilities` | One sigmoid probability per class per tile, in checkpoint class order |
| `test_class_checks` | Rejects a tile source with classes the checkpoint lacks, accepts a different class order, rejects an unknown target |
| `test_make_solver_model` | `make_solver("model")` builds a `ModelSolver` and requires a checkpoint |

### 4.5 Benchmark metrics (`unit_test.py::TestBenchmark`)

| Test | Checks |
|------|--------|
| `test_run_benchmark` | The result carries the solver's name and the number of challenges |
| `test_oracle_is_perfect` | Oracle: pass rate, tile accuracy, precision, and recall are all 1.0 |
| `test_always_wrong_scores_zero` | A solver that gets every tile wrong (`noisy`, `p=0`) scores 0 on every metric |
| `test_counts_cover_every_tile` | Every tile of every challenge is counted once, including failed challenges |
| `test_run_benchmark_is_deterministic` | The same env and solver seeds give equal results |
| `test_invalid_n_raises` (×4) | `n` of 0, -1, 2.5, or `True` is rejected |
| `test_empty_selection_precision` | Precision is 0.0, not a division by zero, when nothing is ever selected |
| `test_random_tile_accuracy` | The random solver gets about half the tiles right |
| `test_compare_solvers*` (×4) | One result per solver in order; every solver sees the same challenges; results match `run_benchmark`; an empty solver list returns an empty list |

### 4.6 Model, training, and checkpoints (`test_train.py`)

| Area | Tests | Checks |
|------|-------|--------|
| Configuration | `test_train_config_defaults`, `test_validate_config_*` | Defaults match the module constants; each bad value (epochs, batch size, lr, …) raises `ValueError` |
| Setup | `test_select_device`, `test_set_seed`, `test_use_bf16_*` | Device choice with and without a GPU (faked with `monkeypatch`); seeding is repeatable; bf16 only on a CUDA GPU that supports it |
| Data | `test_get_train_transform`, `test_build_datasets_*`, `test_build_loaders_*` | Augmentation gives normalized 3×224×224 tensors and is repeatable under a seed; train and val splits load with matching class order; missing splits and unknown val classes raise; batches have the right size and cover every sample; train shuffles with a fixed seed, val does not |
| Optimizer | `test_build_optimizer_*` | AdamW with the config's lr and weight decay; the cosine schedule starts at lr, is half at the midpoint, and ends near 0; one step changes the weights |
| Training loop | `test_train_one_epoch_*`, `test_evaluate_*` | One epoch updates weights and steps the scheduler once per batch; loss falls on an easy problem; with zero logits the val loss is exactly log(2); uneven final batches are weighted correctly; evaluation does not change weights |
| History and checkpoints | `test_save_history`, `test_history_path_for`, `test_checkpoint_round_trip`, `test_save_checkpoint_rejects_bad_input`, `test_load_checkpoint_rejects_mismatch` | History JSON is written next to the checkpoint; a checkpoint reloads with the same weights, classes, and thresholds; mismatched classes, heads, or architectures are rejected |
| Command line | `test_parse_args_*`, `test_main_*` | Flags map onto the config; conflicting flags are rejected; a CUDA out-of-memory error prints a `--batch-size 64` hint; missing data returns exit code 1 |

### 4.7 GUI (`unit_test.py::TestCaptchaApp`)

| Test | Checks |
|------|--------|
| `test_init` | The window builds with the environment, tile size, a loaded challenge, and an empty selection, not yet submitted |
| `test_load_challenge` | Loading a new challenge leaves a challenge on screen |
| `test_toggle_tile_selection` | Clicking a tile selects it; clicking again deselects it |
| `test_submit` | Submitting a selection marks the challenge as submitted |

---

## 5. Integration Tests

These tests run real modules together instead of mocking each other's parts.

| Pipeline | Tests | Checks |
|----------|-------|--------|
| Environment + tile source + solver + benchmark | `unit_test.py::TestBenchmark` (oracle, noisy, compare tests) | Real challenges from `SyntheticTileSource`, solved by real solvers and scored by the real grader, give the expected metrics |
| Folder images → environment → benchmark | `test_env_fills_sources`, `test_benchmark_with_folder_source` | Challenges built from a temporary image folder record each tile's file; one folder source can be shared across `compare_solvers` runs, and the oracle passes every challenge |
| Checkpoint → `ModelSolver` → benchmark | `test_benchmark_runs` | A saved model loads into `ModelSolver` and runs through `compare_solvers` on a folder source with the expected recall and pass rate |
| Dataset → training loop → checkpoint → reload | `test_fit_synthetic`, `test_fit_is_reproducible`, `test_fit_writes_history_every_epoch`, `test_checkpoint_round_trip` | A short real training run writes a loadable checkpoint and history JSON; two runs with the same seed give the same history; the history is rewritten after each epoch so it can be plotted live |
| Command line → whole pipeline | `test_main.py` (all 7) | `python main.py bench` runs oracle, random, and noisy on synthetic tiles (oracle scores 100%); runs a model checkpoint on a folder split on the CPU; gives the same table for the same seed; reports bad input with exit code 1; warns when benchmarking the train split; `play` builds a seeded environment and starts the GUI |
| Environment + GUI | `unit_test.py::TestCaptchaApp` | The GUI drives a real `CaptchaEnv` with synthetic tiles through load, select, and submit |

---

## 6. System Tests (manual)

These are run by hand on the real dataset, after it is built with `prepare_dataset.py` and a model is trained. Their results are in the README's **Results** section.

| # | Test | Steps | Pass criteria |
|---|------|-------|---------------|
| S1 | Dataset build | `python prepare_dataset.py` | `Image-Data/{train,val,test}` each hold 4 class folders with 700 / 150 / 150 images per class; manifest, license, and statistics CSVs are written |
| S2 | Training | `python -m Library.train --data Image-Data --epochs 30 --out checkpoints/model_30ep.pt` | Train loss falls each epoch; the best checkpoint (lowest val loss) is saved; val accuracy is above 90% |
| S3 | Training curves | `python Training/plot_history.py --history checkpoints/model_30ep_history.json` | Plot shows train and val loss and val accuracy with the best epoch marked |
| S4 | Baseline benchmark | `python main.py bench --data Image-Data/test -n 1000 --seed 0` | Oracle 100%; random about 0.2% (1/512); noisy (`p=0.9`) about 39% (0.9⁹) |
| S5 | Model benchmark | `python main.py bench --data Image-Data/test -n 1000 --seed 0 --solver oracle random noisy model --checkpoint checkpoints/model_30ep.pt` | The model's pass rate beats the noisy baseline |
| S6 | GUI | `python main.py play --data Image-Data/test` | Tiles show real images; selecting and submitting updates the score; **Next** loads a new challenge |

### Recorded results (1000 challenges, seed 0, `Image-Data/test`)

| Solver | Pass rate | Tile accuracy | Precision | Recall | Result |
|--------|-----------|---------------|-----------|--------|--------|
| `oracle` | 100.0% | 1.000 | 1.000 | 1.000 | Pass (S4) |
| `random` | 0.2% | 0.497 | 0.383 | 0.488 | Pass (S4) |
| `noisy` (`p=0.9`) | 40.3% | 0.902 | 0.854 | 0.902 | Pass (S4) |
| `model` (`model_30ep`) | 61.1% | 0.946 | 0.958 | 0.899 | Pass (S5) |

Best val accuracy for S2 was 96.8% (`model_30ep`, epoch 7).

---

## 7. Pass Criteria and Reporting

- A change is ready to merge when `python -m pytest Unit-Tests` passes with no failures, both locally and in the GitHub Actions CI run on both Python versions.
- A failing test is fixed in code, or the test is corrected if its assumption was wrong. Tests are never skipped to make the suite pass.
- System test results are updated in the README whenever the model, dataset, or benchmark changes.

---

## 8. Known Issues and Limitations

- **Tcl errors on Windows.** The GUI tests can fail with `TclError: Can't find a usable init.tcl` because of a clash between pytest's output capture and Tcl. This only affects test runs. Run with `--capture=sys`.
- **The GUI tests need a display.** On a headless Linux machine, run them under `xvfb-run`, as CI does.
- **Synthetic tiles are only for testing.** A model can tell synthetic tiles apart by color alone, so the automated tests check that the code is correct, not how accurate the model is. Accuracy comes only from the system tests on `Image-Data/test`.
- **Optimistic system results.** Every test image is a close crop of one object, and there are no background tiles, which real challenge grids include.
