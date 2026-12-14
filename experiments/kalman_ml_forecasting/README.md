Kalman ML Forecasting

This experiment forecasts UAV boxes with a configurable constant-velocity,
constant-acceleration, or coupled Kalman
baseline plus learned residual dynamics from rendered or indexed FRED events.

[Event representations, body and propeller sensitivity](focus/README.md)
compares six event formats on the same FRED windows and uses matched simulator
replays to separate blade visibility, body visibility and rotor speed.
[Interactive patch-deletion heatmaps](focus/results/heatmaps.html) show how
removing a region changes the forecast and its error.

Model
- State is `[cx, cy, w, h, vx, vy, vw, vh]` in normalized box coordinates.
- The learned residual model defaults to a fixed constant-velocity transition,
  `p_{t+1} = p_t + v_t dt`; `model.rollout_transition: configured_kalman`
  instead uses the configured 8-D Kalman transition.
- The learned branch predicts acceleration residuals from `event_images` and
  optional RGB:
  `x_{t+1} = F x_t + delta_x_t`.
- In code, `delta_x_t` comes from a multi-branch CNN/ResNet encoder over
  `xt_my`, `yt_mx`, `cstr3`, `rgb`/`padded_rgb`, or any other rendered
  representation listed in `data.representations`.
- The branch follows the object detection experiment pattern: one encoder per
  representation, concatenated pooled features, then an MLP head.
- The Kalman baseline is separate from the learned model. It is initialized
  fresh for each sample and only filters the configured history window, for
  example `0.4 s`, before rolling forward without future measurements.
- The linear extrapolation baseline follows the paper-style setup: estimate
  velocity from the last four observed poses, then roll forward with constant
  velocity. We apply the same last-four linear fit to all box channels
  `(cx, cy, w, h)`.

Data
- Set `data.event_image_source: indexed` to render event images on demand from
  `<events_root>/<folder>/Event/events.raw` and its OpenEB v2
  `events.raw.tmp_index`. `events_root` defaults to `data.root` if set, otherwise
  `data.labels_root`. No pre-rendered event PNGs or render manifests are needed.
  `data.image_window_ms` determines the exact causal window ending at each
  label timestamp. Indexed mode requires `image_window_mode: trailing` and
  explicit sequence folders from split files. It uses the standard forecasting
  sampler, so track alignment, sample limits, decorrelation, box augmentation,
  spatial cutouts, and representation sequences remain available. Sequence
  stride is measured in actual label frames. Bounded event caches are reused
  through `FREDDataset`; DataLoader workers can use the indexed reader without
  sharing file handles. `data.event_cache_bytes` defaults to 32 MiB per worker;
  the dataset sample cache stores event references rather than rendered pixels.
  RAW/header/index reads retry temporary access or sharing conflicts up to eight
  times (4.5 seconds of backoff), warning with the path and requested window.
  Interrupted windows restart with a fresh decoder. Missing files, invalid
  indexes, and other data errors still fail immediately; persistent access
  failures propagate after the retry limit.
- `data.event_image_source: rendered` is the backward-compatible default.
  Indexed mode always renders event branches from RAW even if PNGs exist;
  `rgb`, `padded_rgb`, and `event_frames` retain their existing file readers.
  `data.backend: raw` is the separate hierarchical MAE adapter; leave that
  setting unset when using indexed inputs with the standard residual model.
- Enable `data.instance_cache` to reuse the final indexed event-image tensors
  and optionally RGB cutouts:

  ```yaml
  data:
    event_image_source: indexed
    instance_cache:
      enabled: true
      include_rgb: true  # optional; default false; caches rgb and padded_rgb
      dir: outputs/kalman_indexed_cutouts  # optional; defaults to data.cache_dir
      compression_level: 1
    box_augmentation:
      enabled: false
  ```

  The default `mode: lazy` fills on first access, after sample limits, track selection and
  decorrelation. Only cutouts actually fetched by the loader are written; the
  first epoch still renders cache misses. Later epochs/runs read losslessly
  compressed float32 tensors after all resizing, cropping and normalization.
  Raw event arrays and intermediate full images are never cached. With
  `include_rgb: true`, `rgb` and `padded_rgb` (including sequences) also reuse
  finished cutouts without reopening, decoding or resizing the source images.
  This works with indexed inputs, RGB-only datasets, and rendered mode; rendered
  event branches and dataset-native event frames keep their usual readers.
  Existing event caches extend in place when RGB is enabled. Boxes, times and other
  sample metadata remain in the existing `data.cache_dir` sample cache.

  Set `mode: eager` to finish all eligible cutouts for the **entire selected
  dataset** before training starts, including every representation-sequence
  frame and the final partial batch:

  ```yaml
  data:
    instance_cache:
      enabled: true
      mode: eager
      include_rgb: true
      dir: outputs/kalman_indexed_cutouts
      compression_level: 1
      precompute:
        num_workers: 0
        batch_size: 32
        pin_memory: false
        prefetch_factor: 1
        multiprocessing_context: spawn
        timeout: 0
        log_every: 100
  ```

  `precompute` settings are independent of `train.*`. Zero workers builds in
  the main process and uses the least memory; increase `num_workers` to render
  in separate processes. `batch_size` groups samples into worker tasks without
  stacking images. Workers write cutouts directly and return only completion
  counts, so pinning has no tensor payload to accelerate; leave `pin_memory`
  false. `prefetch_factor` is the number of queued tasks per worker. Workers
  always exit after this pass, before training loaders start. Spawn is the
  default; `forkserver` is also allowed where supported. Fork is excluded to
  avoid inheriting SQLite, CUDA, or native thread-pool state. `timeout` sets
  seconds to wait for a worker result (including startup); zero disables it
  and is required with zero workers. `log_every` controls progress in batches.

  Precomputation runs after track selection, sample caps, random subsets and
  decorrelation, separately for each constructed split. Training and per-epoch
  evaluation datasets finish before the first epoch; a final-only test dataset
  is prepared when it is constructed for final evaluation. Existing entries
  are reused and missing entries appended, so interrupted builds resume on
  the next run. Failures abort dataset construction with sample, representation
  and source context. After a successful eager pass, an eligible cache miss
  raises an error instead of rendering during training. This completion state
  belongs to the constructed dataset, not a persistent global cache marker.
  Rendered event branches, native event frames and RGB without `include_rgb`
  remain on their existing readers. Empty datasets skip precomputation.

  Storage is one appendable `indexed_cutouts_v1.sqlite3` file, using standard
  Python SQLite and zlib without extra dependencies. Individual sequence frames
  share entries when their reference, pixel crop and preprocessing match. Keys
  exclude sample limits, subset selection, split names and sequence lengths,
  so smaller subsets reuse a larger cache and larger subsets append only
  missing cutouts. Share the same directory across compatible runs. Changed
  render/crop/normalization settings or source-image/RAW/index path, size or modification
  time produce new entries. Source files must stay unchanged during a run.
  Old entries are retained; stop users of a cache before deleting its directory
  to reclaim space. Changing renderer/preprocessing code requires clearing the
  cache or bumping `IndexedInputCache.VERSION`.

  SQLite WAL supports concurrent loader readers/writers with process-local
  connections and atomic inserts, including interrupted builds. Use a local
  disk (preferably SSD); WAL is unsuitable for network filesystems. Compression
  levels range from 0 to 9 (default 1 favors speed), without quantization or
  float16 conversion. Disk use can still be substantial. Enabling the cache
  with box augmentation on the same split raises an error.
  Cache initialization, reads and writes retry brief Windows sharing/access
  locks and SQLite busy/locked or temporary I/O errors. Failed database attempts
  reopen their connections; inserts remain atomic and safe to repeat. Retries
  use the RAW reader's eight attempts and 4.5 seconds of backoff, with a short
  100 ms SQLite busy timeout per attempt. A warning names the operation and
  path; persistent failures propagate. Missing sources, corrupt databases and
  full disks fail immediately. Source fingerprint checks, RGB image reads and
  the existing sample-metadata cache also use the file-access retry helper.
  See the [real-data cache benchmark](INPUT_CACHE_BENCHMARK.md) for measured
  loading/training speedups with event-only caching and a repeatable benchmark
  command. Add `--include-rgb` to benchmark caching RGB as well.
- New formats are `time_surface`, `time_surface_linear`,
  `multi_channel_time_surface`, `event_stack`, and `voxel_grid`. They support
  configurable channel counts, grid aliases, and mixing with existing formats.
  Indexed inputs use float tensors directly; voxel values remain signed.
  See [channel definitions, tensor export, and visualization settings](../../docs/event_representations.md).
  Set `data.time_surface_tau_ms` to override exponential decay (default:
  `image_window_ms / 3`). Indexed `cstr3_fixed` requires `data.cstr_max_count`.

```yaml
data:
  event_image_source: indexed
  events_root: datasets/FRED
  labels_root: datasets/FRED
  representations: [multi_channel_time_surface, event_stack, padded_rgb]
  image_sizes:
    multi_channel_time_surface: [640, 360]
    event_stack: [640, 360]
    padded_rgb: [640, 360]
  image_window_ms: 100.0
  image_window_mode: trailing
  time_surface_tau_ms: 30.0
  representation_sequences:
    multi_channel_time_surface: {length: 4, stride: 1}
  representation_options:
    # Four decay scales for each polarity -> eight float channels.
    multi_channel_time_surface: {decay_ms: [5, 10, 20, 40], split_polarity: true}
    # Five time bins for each polarity -> ten float channels.
    event_stack: {bins: 5, split_polarity: true}
visualization:
  event_images:
    mode: auto
    by_representation:
      event_stack: {mode: grid, columns: 5, labels: true}
```

- Apply the above overrides to `configs/base.yaml`, retaining its split files,
  track settings, and model/training configuration. `image_sizes` are source
  image sizes; the usual spatial cutout determines the final encoder size.
- Encoder channels are inferred per representation from
  `data.representation_options`, so RGB can use three channels while an event
  branch uses ten. No manual changes to `model.backbone.in_channels` are needed.
  The temporal sequence axis remains separate: `[B,T,C,H,W]` uses `T` images,
  each with `C` representation channels. Increasing bins changes `C`, while
  increasing `representation_sequences.length` changes `T`.
- Precomputed tensors are also supported: set `event_image_source: rendered`
  and store float `[C,H,W]` `.npy` files or `.npz` archives containing `tensor`,
  using the existing `<label_stem>_<representation>` naming convention.
  `scripts/render_fred_tensors.py` exports these tensors and separately named
  PNG previews from the same YAML. Rendering options belong in
  `data.representation_options`; display choices belong in
  `visualization.event_images` and never change training data.
- Samples are track-aligned from `cleaned_tracks.txt` and anchor label times in
  `Event_YOLO`.
- Each sample uses one anchor image at time `t`, past boxes up to `t`, and
  future boxes after `t`. `(history_ms / 1000) / label_period_s` determines the
  rounded number of observed points, including the anchor;
  `(forecast_ms / 1000) / label_period_s` determines the rounded number of future
  points. At FRED's cadence, 400 ms history and 800 ms forecast give 12 observed
  points and 24 future points, spanning 35 timestamp intervals.
- Set `data.min_track_duration_ms`, for example `1200.0`, to require both whole
  tracks and forecast-window candidates to span at least that long. This keeps
  the selected anchor samples stable when reducing `forecast_ms`; the emitted
  tensors still use the configured `history_ms` and `forecast_ms`.
- Event windows should be rendered with `--window-mode trailing` to avoid future
  leakage.
- `rgb` and `padded_rgb` can be read directly from the FRED sequence folders if
  a rendered aligned PNG does not exist.
- `event_frames` can read pre-rendered dataset frames directly from
  `datasets/FRED/<folder>/Event/Frames`. This representation is only usable for
  folders where that directory exists; with `filter_missing_representations:
  true`, folders/samples without it are skipped.
- `data.representation_sequences` turns selected representations into causal
  sequences ending at the anchor. `length` is the image count and `stride` is
  measured in label frames. All frames use the same final-anchor spatial crop.
  A shared 2-D encoder processes the frames, then
  `model.temporal_aggregation.type` selects `mean`, `max`, `last`, or a
  unidirectional `gru`.

```yaml
data:
  representations: [cstr3_fixed, padded_rgb]
  image_window_ms: 33.333
  representation_sequences:
    cstr3_fixed: {length: 12, stride: 1}
    padded_rgb: {length: 12, stride: 1}
model:
  temporal_aggregation:
    type: gru
    hidden_dim: 128
    layers: 1
```

- `data.spatial_cutout` can mask inputs around the box at the final history
  time. `box_scale`/`box_fraction` uses the current box size times `scale`;
  `fixed_pixels`/`fixed` uses `size_px` and returns real cropped tensors of
  that size. `xt*` cuts only the x axis, `yt*` cuts only the y axis, and
  temporal axes keep their full length. Add `by_representation` to override
  any cutout setting for an individual format. Values are always image-axis
  values in `[width, height]` order: they are not swapped or otherwise
  reinterpreted for XT/YT. Accordingly, XT uses the provided width while its
  temporal height remains intact, and YT uses the provided height while its
  temporal width remains intact. Exact representation names take precedence;
  grid aliases such as `xt_my_10x10` fall back to an `xt_my` override.
  `event_count_normalization` optionally rescales event-count channels after
  the crop/mask is made. It accepts `none` (the backward-compatible default),
  `min_max`, `max`, `joint_min_max`, or `joint_max`. Per-channel modes scale
  each count channel separately; joint modes use one scale across all count
  channels and therefore preserve the relative strength of positive and
  negative events. The output range is `[0, 255]` in image terms (`[0, 1]` in
  the loaded tensors). Automatic channel selection covers CSTR3's green count
  channel and the red/blue count channels in XY, XT, YT, `xt_my`, `yt_mx`, and
  their grid aliases; timestamp/position channels are left unchanged. For a
  custom rendered format, use the mapping form with explicit RGB indices or
  names, for example `{mode: min_max, channels: [red, blue]}`. A
  `by_representation` override can select a different mode or disable it for a
  particular format.

```yaml
data:
  spatial_cutout:
    mode: fixed_pixels
    size_px: [64, 64]  # default for representations without an override
    fill: 0.0
    event_count_normalization: min_max
    by_representation:
      cstr2:
        size_px: [160, 120]
      xt:
        size_px: [192, 64]  # width is x; height is the unchanged t axis
      yt:
        size_px: [64, 144]  # width is the unchanged t axis; height is y
      cstr3_fixed:
        event_count_normalization: none  # retain its render-time fixed scale
```

- `data.box_augmentation` optionally adds center-offset and size noise to boxes
  on selected splits. It is off by default. Set `enabled: true`, select split
  names with `splits`, and enable `cache`, `live`, or both. Cache augmentation
  is sampled reproducibly from `data.seed` when a cache is created; live
  augmentation is redrawn for every `Dataset.__getitem__` call (and therefore
  every training fetch). `center_offset_fraction: [x, y]` gives maximum
  absolute offsets as fractions of the current box width and height, while
  `size_scale_range: [min, max]` independently scales width and height. Use
  `target: past` to simulate noisy detector inputs while retaining clean
  forecast targets, or `all`/`future` to augment those boxes too.

For example, this adds fixed cached noise and fresh per-fetch noise only to the
training split:

```yaml
data:
  box_augmentation:
    enabled: true
    splits: [train]
    cache: true
    live: true
    center_offset_fraction: [0.15, 0.15]
    size_scale_range: [0.85, 1.25]
    probability: 1.0
    shared_across_sequence: false
    target: all
    clip_to_frame: true
```

Export original-track tracklets

Export a configured split without loading images or events:

```bash
python experiments/kalman_ml_forecasting/export_tracklets.py --config experiments/kalman_ml_forecasting/configs/base.yaml --split train --seed 123 --output-dir outputs/original_train_tracklets
```

This uses **only `<labels_root>/<folder>/tracks.txt`**, regardless of
`data.tracks_file`. Folders without that exact file are skipped, including
folders with only `cleaned_tracks.txt`. Original tracks are interpolated onto
the `Event_YOLO` label timestamps with the same alignment and normalized
`[cx, cy, w, h]` boxes as the forecasting dataset. Box augmentation is disabled.
No rendered representations, RAW events, sample caches or cutout caches are
read or created, and missing images do not exclude tracklets.

`--split` selects a configured split name, including `train_eval`. Selection
follows training: `train`/`train_eval` use the configured folder holdout when
enabled; otherwise `train_eval` reads `data.train_eval_source_split` (default
`train`). Split-specific `max_tracks_*`, `max_samples_*` and decorrelation
settings apply. `--seed` overrides `data.seed`; omit it to use the config.
The usual dataset seed offsets apply (`train`: 0, `train_eval`: 1, `val`: 2,
`test`: 3, other names: 4). Explicit holdout/decorrelation seeds retain their
configured values. Holdout folders are selected before folders without
`tracks.txt` are removed, preserving the configured train/evaluation boundary.

The nominal 1.2-second export window means **36 points (35 intervals) at FRED's
cadence**: 12 observed points including the anchor, followed by 24 future points.
At the 33,333 us cadence, the actual first-to-last timestamp span is 1.166655 s;
`duration_s` and `num_intervals` report that actual span and interval count.
The nominal minimum is 1.2 seconds (or `data.min_track_duration_ms` if larger),
converted to a rounded point count. Configured history and forecast point counts
are retained; the future is extended only when needed to reach that total point
count. Other label rates use the corresponding rounded point count. This also
exports full-length windows when the config uses a shorter forecast. Actual
durations are checked against the interval span of the minimum point count,
allowing one timestamp tick per interval of quantization,
before sample caps and decorrelation. Windows and tracks lacking the required
intervals are excluded. These original-track, full-length exports can differ
from training samples built from cleaned tracks, shorter prediction horizons,
augmented boxes, or representation-availability filters.

The output directory contains:

- `tracklets.jsonl`: one complete tracklet per line, with past/future boxes
  and times in seconds, interval count, label stems, anchor, folder, source file, original
  track ID, exported track ID and tracklet ID. It can be read line by line
  with Python's standard `json` module.
- `tracklets.csv`: a compact index for manual inspection, with IDs, folder,
  start/anchor/end times, duration, interval count and point counts.
- `manifest.json`: selection settings, seeds, timestamp units, counts,
  skipped folders, eligible/exported folders and exported track ID mappings.

Original integer track IDs are preserved. If files reuse an ID, the first
folder in sorted order keeps it and later collisions receive IDs above the
largest original ID in the eligible split. IDs are reserved before sample
selection so changing caps or seeds does not renumber a surviving track.
`original_track_id` always records the source ID. Each `tl_<sha256>` tracklet
ID identifies its folder, original track, anchor and label window, independently
of selection order and remapped track IDs. Re-running an unchanged config and
seed produces the same tracklet records. An empty selection writes an empty
JSONL, a CSV header and a manifest with zero counts. Paths, including those
inside the config, follow the training CLI convention and are relative to the
working directory; run the command from the repository root.

Render

```bash
python scripts/render_fred_splits.py --split-file datasets/FRED/dataset_splits/canonical/train_split.txt --output-root outputs/fred_reps --representation "xt_my;yt_mx;cstr3" --window 400000 --window-mode trailing --temporal-bins 224 --retain-spatial-dimensions --event-source raw --num-workers 6 --include-empty
python scripts/render_fred_splits.py --split-file datasets/FRED/dataset_splits/canonical/test_split.txt --output-root outputs/fred_reps --representation "xt_my;yt_mx;cstr3" --window 400000 --window-mode trailing --temporal-bins 224 --retain-spatial-dimensions --event-source raw --num-workers 4 --include-empty
```

`cstr3_fixed` keeps the CSTR timestamp channels but normalizes its green count
channel with a fixed value rather than each image's maximum. Estimate that
value on the training split only; reported percentiles use active pixels:

```bash
python scripts/calculate_cstr3_max_count.py --split-file datasets/FRED/dataset_splits/canonical/train_split.txt --window 33333 --window-mode trailing --event-source auto --output-json outputs/cstr3_count_scale.json
```

Render using the reported `recommended_max_count`. Counts at or above the
provided value map to full green and are clipped:

```bash
python scripts/render_fred_splits.py --split-file datasets/FRED/dataset_splits/canonical/train_split.txt --output-root outputs/fred_reps --representation "cstr3_fixed" --cstr3-max-count 12 --window 33333 --window-mode trailing --retain-spatial-dimensions --event-source auto --num-workers 6 --include-empty
```

Train

```bash
python experiments/kalman_ml_forecasting/train.py --config experiments/kalman_ml_forecasting/configs/base.yaml
```

Set `train.log_file` to tee stdout and stderr to a log file while still
printing to the terminal. `train.log_file_mode` accepts `w` to overwrite or `a`
to append.

Training workers default to `train.multiprocessing_context: spawn`, avoiding
inherited CUDA/SQLite state on platforms that would otherwise fork. An optional
`train.timeout` (seconds, default 0/disabled) bounds waits for worker results.
`train.pin_memory` pins all tensors in the custom training batch; it can
increase locked host-memory use, especially with prefetching and multiple
persistent evaluation loaders. Lower worker/prefetch counts or disable pinning
when investigating memory pressure.

The trainer and its input workers enable Python's `faulthandler` for native
crash tracebacks on stderr. For rare silent exits, launch with
`python -X faulthandler ...` to cover interpreter/worker startup as well, and
capture process stderr externally: native fault output bypasses the Python
`train.log_file` tee. Eager caching separates decoding/rendering from training,
but does not establish the cause of a native crash or an OS out-of-memory kill.

Inspect Spatial Cutouts

Write source-pixel crops for the configured `data.spatial_cutout` without
stretching them to the frame aspect ratio:

```bash
python experiments/kalman_ml_forecasting/inspect_spatial_cutouts.py --config experiments/kalman_ml_forecasting/configs/base.yaml --folder 8 --count 16 --include-original --draw-anchor-box
```

Useful limits:
- `--folder 8` or repeated `--folder` limits inspection to specific folders.
- `--split train --max-folders 1` selects folders from a configured split.
- `--max-samples 200 --count 16` caps dataset construction and output count.
- `--track-id 12` filters to one or more tracks.
- `--representation xt_my --representation cstr3` writes only selected reps.
- `--representation event_frames` can inspect dataset-native event frames even
  when they are not listed in the training config representations.

Evaluation protocol:
- `train.eval_splits_each_epoch` controls non-training evaluation after each
  epoch. The default evaluates `train_eval`, a capped subset of
  `data.split_files.train`, and `val`.
- To make `train_eval` a disjoint random holdout from `data.split_files.train`,
  set `data.train_eval_split.enabled: true`. The split is folder-level: training
  uses the remaining folders, and `train_eval` uses the held-out folders.
- Best checkpoints are selected with `train.best_metric_split`,
  `train.best_metric`, and `train.best_metric_mode`.
- To keep the test split untouched during training, set `data.split_files.val`
  to a validation split and `data.split_files.test` to the held-out test split,
  then enable `train.run_test_on_best: true`. The script reloads `best.pt` after
  training and writes `train.test_metrics_json`.

Optimize Kalman Parameters

See [Kalman variants and residual training](KALMAN_VARIANTS.md) for the 8-D
fixed/separate/coupled dynamics and diagonal/local/full covariance variants,
training commands, residual-config export, and dataset-shortcut considerations.
The existing 12-D constant-acceleration variant remains supported.

Generate all twelve 8-D variant runs with
[`configs/kalman_variants_sweep.yaml`](configs/kalman_variants_sweep.yaml), using
the existing sweep generator and `D:/datasets/FRED`. See the
[generation and batch export commands](KALMAN_VARIANTS.md#generate-and-launch-the-complete-sweep)
and the [guide for a wider audience](KALMAN_VARIANTS_GUIDE.md).
The [mathematical companion](KALMAN_VARIANTS_MATH.md) introduces the filter
matrices, presents the updates, and specifies each variant's matrix structure.

Tune the Kalman filter trust parameters on the training split only:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman.py --config experiments/kalman_ml_forecasting/configs/base.yaml --trials 200 --objective fde_center_px
```

Maximize a metric such as mIoU:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman.py --config experiments/kalman_ml_forecasting/configs/base.yaml --trials 200 --objective miou --maximize-objective
```

Optimize a weighted objective by minimizing a score. Negative weights maximize
that metric:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman.py --config experiments/kalman_ml_forecasting/configs/base.yaml --trials 200 --objective-weights "fde_center_px=1,ade_center_px=0.25,miou=-100"
```

The optimizer:
- uses only `split_files.train`
- creates an internal tune-train/tune-val split by `(folder, track_id)` so
  overlapping tracklets from the same track do not cross the split
- ignores rendered representation availability because Kalman tuning only uses
  track boxes and timestamps
- does not apply `data.max_samples_train` unless `--max-samples` is passed
- evaluates every candidate by starting a fresh filter for each sample history
  window
- minimizes either `--objective`, the negative of `--objective` with
  `--maximize-objective`, or the weighted sum from `--objective-weights`
- uses the configured `kalman:` block as the initial incumbent, so random
  trials must beat the current config to become the best result
- prints the best parameters in YAML-ready `kalman:` format
- reports last-four linear extrapolation metrics beside the tuned Kalman metrics

By default it uses all available train tracklets. You can cap runtime with:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman.py --config experiments/kalman_ml_forecasting/configs/base.yaml --trials 50 --max-tune-train-samples 2000 --max-tune-val-samples 2000
```

Backprop Optimization

There is also an experimental optimizer that backpropagates through the Kalman
filter applications. It initializes the log-standard-deviation parameters from
the configured `kalman:` block and optimizes the same weighted objective:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman_backprop.py --config experiments/kalman_ml_forecasting/configs/base.yaml --epochs 50 --lr 1.0e-2 --objective fde_center_px
```

Add `--print-params` to print the current parameters in YAML-ready `kalman:`
format after every epoch, even when the validation score does not improve.
By default, only the best parameters are printed at the end.

Weighted objectives work the same way:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman_backprop.py --config experiments/kalman_ml_forecasting/configs/base.yaml --epochs 50 --lr 1.0e-2 --objective-weights "fde_center_px=1,ade_center_px=0.25,miou=-100"
```

To evaluate the validation-selected best parameters once on the configured
held-out `test` split, add `--run-test-on-best`:

```bash
python experiments/kalman_ml_forecasting/optimize_kalman_backprop.py --config experiments/kalman_ml_forecasting/configs/base.yaml --epochs 50 --lr 1.0e-2 --objective fde_center_px --run-test-on-best --output-json outputs/kalman_backprop.json
```

`--test-split-key` selects another entry under `data.split_files` and
`--max-test-samples` provides an optional smoke-run cap. The selected filter's
test metrics and last-four comparison are printed and stored under `test` in
the output JSON. Test samples never participate in training or epoch selection.

Notes:
- `kalman.motion_model` selects `constant_velocity` (the unchanged default,
  with an 8-D box/velocity state) or `constant_acceleration` (a 12-D
  box/velocity/acceleration state)
- constant acceleration adds `initial_accel_std`,
  `initial_size_accel_std`, `process_accel_std`, and
  `process_size_accel_std`; the optimizer tunes these only for that model
- parameters are optimized in log space and clamped by `--min-std`/`--max-std`
- the configured `kalman:` block is the initial incumbent
- mIoU is piecewise differentiable and can have weak gradients when boxes do
  not overlap, so distance-based terms are often useful in the weighted loss

Coupled Transition-Matrix Experiment

`optimize_coupled_kalman.py` is a standalone experiment for learning connections
between the four box channels. Its state is `[cx, cy, w, h, vx, vy, vw, vh]`.
Instead of four independent constant-velocity transitions, it learns every entry
of a continuous-time 8x8 dynamics generator `A` and uses
`F(dt) = matrix_exp(A * dt)`. The initialization is exactly the ordinary
constant-velocity model, while the learned matrix can couple center motion, box
size, and all four velocities.

It reads tracklets from each FRED sequence's `cleaned_tracks.txt` through
`data.tracks_file`. It deliberately does not require rendered representations or
use detector labels as measurements. The training split is divided by
`(folder, track_id)`, so windows from one cleaned track cannot leak between the
internal training and validation subsets.

Learn only the coupled transition and evaluate ADE/FDE (both box and center) and
mIoU on the validation-selected test model:

```bash
python experiments/kalman_ml_forecasting/optimize_coupled_kalman.py --config experiments/kalman_ml_forecasting/configs/base.yaml --epochs 50 --lr 1e-3 --objective fde_center_px --run-test-on-best --output-json outputs/coupled_kalman.json
```

Jointly learn the transition plus initial, process, and measurement noise:

```bash
python experiments/kalman_ml_forecasting/optimize_coupled_kalman.py --config experiments/kalman_ml_forecasting/configs/base.yaml --epochs 50 --lr 1e-3 --optimize-noise --objective-weights "ade_bbox_px=0.25,fde_bbox_px=1,miou=-25" --run-test-on-best --output-json outputs/coupled_kalman_joint.json
```



The JSON records the learned generator, its transition matrix at the median
training timestep (or `--reference-dt`), all noise values, epoch history, and
ADE/FDE/mIoU metrics. `--transition-l2` can regularize the generator toward its
constant-velocity initialization; gradient clipping and a dynamics-entry bound
are enabled by default for safer exploratory runs.

Convert an existing report to a directly usable `kalman:` YAML block:

```bash
python experiments/kalman_ml_forecasting/coupled_report_to_config.py outputs/coupled_kalman_joint.json
```

Or replace the Kalman section in a complete training config:

```bash
python experiments/kalman_ml_forecasting/coupled_report_to_config.py outputs/coupled_kalman_joint.json --base-config experiments/kalman_ml_forecasting/configs/base.yaml --use-for-residual-rollout --output configs/coupled_residual.yaml
```

The converter validates the report and copies the continuous-time
`dynamics_generator` plus all optimized noise standard deviations. It does not
copy `reference_transition`, because that matrix is tied to `reference_dt_s`.
Output files are not overwritten unless `--force` is supplied.
`--use-for-residual-rollout` also applies the two model settings shown below.

To use the coupled filter for residual-model history initialization and for the
future transition underneath the learned acceleration residual, set:

```yaml
model:
  initial_state_source: kalman_filter
  rollout_transition: configured_kalman
```

The imported generator and Kalman noise remain fixed while the residual model
is trained. `rollout_transition: constant_velocity` remains the default and
preserves existing model behavior. `configured_kalman` currently supports the
8-D constant-velocity and coupled states; the 12-D constant-acceleration state
can still be used for filter initialization/features but not residual rollout.

Generate a directly comparable CV/CA optimization sweep with the repository's
normal sweep system:

```bash
python scripts/generate_config_sweep.py --base-config experiments/kalman_ml_forecasting/configs/base.yaml --spec experiments/kalman_ml_forecasting/configs/kalman_motion_model_sweep.yaml --output-dir outputs/kalman_ml_sweeps/kalman_motion_models
```

The generated launchers optimize each motion model independently and write one
JSON history per run. Dotted sweep overrides such as
`kalman.motion_model` and `kalman.process_accel_std` work like other config
fields.

Visualize Tracks

Render one GIF per track for a specific FRED folder. GIF creation is explicit;
the script does not create one unless `--output-gif` is passed:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --backdrop-rep cstr3 --output-gif
```

To visualize the timestamp-aligned raw FRED event stream at ten times the
normal output-frame count and export independently composable layers:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --raw-events --transparent-events --slowdown 10 --output-gif
```

`--slowdown N` emits `N` images for every dataset frame. For raw events, the
time interval ending at the dataset frame is divided into `N` non-overlapping
event slices, so each output image contains newly selected events. Existing
rendered representations, RGB backgrounds, and trajectory overlays are not
recomputed; their image is repeated `N` times. Since every output image still
uses `--duration-ms`, a slowdown of 10 also makes the resulting GIF ten times
longer unless `--duration-ms` is reduced.

Raw events are drawn in blue and red-orange for the two polarities. The loader
uses `datasets/FRED/<folder>/Event/output_events.npz` when available and
otherwise decodes `events.raw`. Control this with `--event-source auto`,
`npz`, or `raw`; `auto` is the default and avoids the slower raw decode when a
cache exists. Event timestamps use `data.label_time_unit` by default. Pass
`--event-time-unit` when the raw stream uses a different number of seconds per
timestamp unit.

`--transparent-events` makes pixels without events transparent. Without it,
the event stream uses a black background and replaces the configured backdrop
in the composite. In both cases trajectory layers are drawn above the events.

`--composition` defines the complete image from back to front. It does not
need `--backdrop-rep`; naming `rgb`, `padded_rgb`, `cstr3`, or another
representation in the composition loads that representation automatically.
Naming `raw_events` also enables raw-event loading, and naming `cv_boxes`
enables the configured Kalman CV layer. For example:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --composition "padded_rgb;raw_events;history_boxes;cv_boxes;gt_boxes" --transparent-events --slowdown 10 --output-gif
```

The standard GIF/MP4 and the PNGs under `composite/` all use this exact custom
order. Layers omitted from the composition are not added implicitly. Individual
generated layers are always exported alongside it.

Reusable layer directories are always written. `--split-layers` is retained as
a deprecated no-op so older commands continue to work. GIF and MP4 creation
remain explicit:

```text
folder_8_track_12_model_layers/
  rgb/              # selected backdrop name; absent with --backdrop-rep none
  background/       # transparent canvas with --backdrop-rep none
  raw_events/       # present with --raw-events
  history_boxes/
  prediction_boxes/
  gt_boxes/
  cv_boxes/         # present with --include-cv or --include-last4
  composite/
```

Trajectory and raw-event PNGs have RGBA transparency, making them suitable for
later video or GIF composition. A selected backdrop layer retains its source
image. With `--backdrop-rep none`, the exported `background` layer is
transparent.

Output controls:

- `--output-gif` writes the active composition as GIF.
- `--output-mp4` writes the active composition as MP4.
- `--output-composition-gif` and `--output-composition-mp4` use the custom
  order supplied by `--composition`.
- Numbered PNG layers are always written for later composition.

No media output control is required because the PNG layers are always
produced. MP4 frame rate is derived from `--duration-ms` as
`1000 / duration_ms`. MP4 has no alpha channel, so transparent areas become
black.

Every layer frame is saved as soon as it is ready. The renderer does not retain
all slowdown frames in RAM, and GIF/MP4 encoding reads the saved `composite/`
sequence incrementally. Large slowdown values therefore primarily increase
disk usage and rendering time rather than memory usage. When rerendering the
same track, stale PNG tail frames from an earlier, longer render are removed.

A custom composition is a semicolon-separated, back-to-front layer order. For
example, the following puts RGB at the back, then events, history, Kalman CV,
and ground truth at the front. No backdrop option is required:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --composition "rgb;raw_events;history_boxes;cv_boxes;gt_boxes" --output-composition-gif --output-composition-mp4
```

Layer names are exact. Available names depend on the render options:
`background` (when backdrop is `none`), the lower-case backdrop representation
such as `rgb` or `cstr3`, `raw_events`, `history_boxes`, `prediction_boxes`,
`cv_boxes`, `gt_boxes`, and `composite`. A requested composition fails clearly
if a named layer was not generated.

Use `padded_rgb` when composing with raw events or boxes in event-camera
coordinates:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --composition "padded_rgb;raw_events;history_boxes;gt_boxes" --output-composition-mp4
```

It can also be exported without becoming the standard backdrop by passing
`--layer-rep padded_rgb`. `--layer-rep` is repeatable, so multiple source image
representations can be saved in the same layer directory and used in later
compositions:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --backdrop-rep none --layer-rep rgb --layer-rep padded_rgb --raw-events
```

The projection representations `xt`, `xt_my`, `yt`, and `yt_mx` can also be
exported as synchronized comparison layers:

```bash
python experiments/kalman_ml_forecasting/visualize_tracks.py --config experiments/kalman_ml_forecasting/configs/base.yaml --checkpoint outputs/kalman_ml_forecasting_ckpt/best.pt --folder 8 --composition "padded_rgb;raw_events;history_boxes;gt_boxes" --layer-rep xt --layer-rep xt_my --layer-rep yt --layer-rep yt_mx
```

These four layers keep the exact resolution of their rendered source PNGs;
they are not resized to `data.frame_size`. Their numbered filenames still
match the other layer folders, making them suitable for side-by-side layouts.
Because temporal projections use different coordinate systems and may have
different dimensions, they cannot be alpha-composed with spatial layers unless
the dimensions already match. The compositor reports a size mismatch instead
of silently scaling them.

To try multiple compositions without loading the dataset or running inference
again, compose the automatically written PNG directory:

```bash
python experiments/kalman_ml_forecasting/compose_track_layers.py --layers-dir outputs/kalman_ml_forecasting_track_vis/8/folder_8_track_12_model_layers --composition "rgb;raw_events;history_boxes;cv_boxes;gt_boxes" --output-gif outputs/compositions/track_12.gif --output-mp4 outputs/compositions/track_12.mp4 --duration-ms 120
```

Run this command repeatedly with different `--composition` strings and output
paths. The standalone compositor accepts `--output-gif`, `--output-mp4`, or
both; unlike the renderer, these options take explicit destination paths.

Useful options:
- `--backdrop-rep` is a legacy shortcut used only when `--composition` is omitted; new commands should put the desired background layer directly in `--composition`
- `--layer-rep padded_rgb` to export an additional named representation layer; repeat the option for more layers
- `--layer-rep xt`, `xt_my`, `yt`, or `yt_mx` to export native-resolution temporal projection layers with matching frame filenames
- `--track-id 12 --track-id 25` to render only selected tracks
- `--max-tracks 10` to cap a batch render
- `--max-frames-per-track 200` to cap GIF length
- `--duration-ms 120` to set the display duration of every output image
- `--output-gif` or `--output-mp4` to write the standard composite
- `--output-composition-gif` or `--output-composition-mp4` to write `--composition`
- `--composition "rgb;raw_events;history_boxes;cv_boxes;gt_boxes"` for back-to-front composition order
- `--slowdown 10` to emit ten output images per dataset frame
- `--raw-events` to render time-sliced events instead of only a pre-rendered event representation
- `--transparent-events` to give the raw-event layer a transparent background
- `--event-source auto|npz|raw` to choose the FRED event reader
- `--event-time-unit 1e-6` to override seconds per raw timestamp unit
- `--split-layers` is a deprecated no-op; PNG layer sequences are always written
- `--include-cv` to draw the configured Kalman CV baseline in cyan alongside the learned prediction
- `--include-last4` to draw the last-four linear extrapolation baseline in cyan
- `--baseline-only` to render configured Kalman predictions without loading a checkpoint

The overlay colors are:
- blue: history boxes
- yellow: learned predicted boxes
- green: future ground truth boxes
- cyan: optional Kalman or last-four extrapolation baseline

Ground truth is drawn after the prediction in the composite so an overlapping
yellow prediction cannot hide the green ground-truth outline. The split layers
also preserve each color independently when trajectories overlap.

Motion Fields

Estimate center acceleration at each forecast anchor by fitting a constant
acceleration curve over the same history+future window used by forecasting.
The same fit also gives the anchor velocity:

```bash
python experiments/kalman_ml_forecasting/acceleration_field.py --config experiments/kalman_ml_forecasting/configs/base.yaml --split train --max-folders 20 --max-samples 5000 --grid-cols 24 --grid-rows 14
```

The script writes sample data as `.npz` and `.csv`, plus two PNGs:
- center position bins -> mean center acceleration
- center velocity bins -> mean center acceleration

Use `--velocity-bin-min` and `--velocity-bin-max` to force the same velocity
axis bounds on both axes when comparing two splits. Use `--velocity-bin-abs`
to set mirrored bounds on both axes, for example `--velocity-bin-abs 1200`
means `[-1200, 1200]`. Use
`--velocity-bin-x-min`/`--velocity-bin-x-max` or the aliases
`--velocity-bin-horizontal-min`/`--velocity-bin-horizontal-max` to set the
horizontal `vx` range separately, and `--velocity-bin-y-min`/`--velocity-bin-y-max`
or `--velocity-bin-vertical-min`/`--velocity-bin-vertical-max` for the vertical
`vy` range. The shorter mirrored axis forms are `--velocity-bin-x-abs` and
`--velocity-bin-y-abs`, with horizontal/vertical aliases. If `matplotlib` is
installed it uses quiver plots; otherwise it falls back to a PIL renderer.

Correlation Table Experiment

Run the motion-prior predictability experiment used for paper table
`tab:correlation`:

```bash
python experiments/kalman_ml_forecasting/correlation_table_experiment.py --config experiments/kalman_ml_forecasting/configs/base.yaml --output-dir outputs/kalman_ml_correlation_table
```

By default it evaluates `train`, `train_eval`, and `test`, and writes:
- `correlation_table_rows.csv`
- `correlation_table_rows.jsonl`
- `correlation_table_summary.json`

Each output row contains `split`, `decorrelated`, `samples`,
`mean_abs_corr`, `mean_r2`, and `mean_accel_norm`, matching the columns needed
for `tab:correlation`. The `decorrelated=no` rows are measured on the candidate
pool after the optional `data.decorrelation.random_subset_*` stage but before
greedy decorrelation, so the before/after rows use the same initial pool when a
random pre-subset is configured.

Create the LaTeX table from any of those output files with:

```bash
python experiments/kalman_ml_forecasting/format_correlation_table.py outputs/kalman_ml_correlation_table/correlation_table_summary.json --output experiments/kalman_ml_forecasting/paper/tables/correlation_table.tex
```

Use `--fragment` to write only the `tabular` environment instead of a complete
`table` environment.

Decorrelated Track Subsets

For training, prefer sample-level decorrelation in the dataset config. This
drops individual forecast windows, not whole tracks:

```yaml
data:
  decorrelation:
    enabled: true
    splits: ["train", "train_eval", "val"]
    method: greedy
    keep_fraction: 0.5
    feature_mode: motion_priors
    greedy_candidates: 64
    mean_accel_weight: 0.0
```

After the normal `max_samples_*` cap is applied, the dataset fits the same
center constant-acceleration curve for each remaining forecast window, then
greedily removes samples so `[ax, ay]` is less predictable from the configured
motion features. The default `motion_priors` mode uses centered image position,
velocity, distance-to-center, and speed so the selection penalizes the visible
edge-toward-center and high-speed-toward-lower-speed trends. `centered` uses
only centered position and velocity, while `raw` preserves normalized
top-left-origin position features. The sample cache key includes these settings,
so changing them rebuilds the cached dataset.

To make several runs start from exactly the same candidate sample pool, add a
random pre-subset stage before greedy decorrelation:

```yaml
data:
  decorrelation:
    enabled: true
    method: greedy
    random_subset_fraction: 0.5
    random_subset_seed: 123
    keep_fraction: 0.5
```

This first keeps a deterministic random `50%` of the capped samples, then runs
greedy decorrelation on that shared pool and keeps `50%` of the pre-subset. Use
`random_subset_samples` instead of `random_subset_fraction` for an exact count.

For a simple random baseline with no decorrelation scoring, set:

```yaml
data:
  decorrelation:
    enabled: true
    method: random
    keep_fraction: 0.5
    random_seed: 123
```

By default the score centers acceleration targets, so it removes feature-linked
acceleration predictability but not a constant acceleration bias. Set
`mean_accel_weight` to a small positive value to add
`mean_accel_weight * ||mean([ax, ay])||` to the greedy-removal score. This term
uses raw fitted acceleration in px/s^2, so weights should usually be much
smaller than the unitless `corr_weight` and `r2_weight`.

Each split listed in `splits` is decorrelated independently when that dataset is
built, so `["train", "train_eval", "val"]` runs three separate selections on
three separate sample pools. Use `["all"]` to apply the same rule to every
constructed split. Leave `seed` blank to use the dataset seed, which is already
offset by split; set it explicitly only when you want the same candidate
sampling seed everywhere. `random_subset_seed` and `random_seed` default to the
same seed when left blank.

The decorrelation log reports before/after values (`before->after`) for the
score, mean absolute Pearson correlation (`mean_abs_corr`), mean ridge linear
R-squared across the acceleration axes (`mean_r2`), mean acceleration norm,
absolute fitted acceleration magnitude `|a|`, and turning acceleration
`|a_perp|`, where `a_perp` is the acceleration component perpendicular to fitted
velocity.

The standalone script still exists for producing a coarse track-level manifest:

```bash
python experiments/kalman_ml_forecasting/decorrelate_track_subset.py --config experiments/kalman_ml_forecasting/configs/base.yaml --split train --keep-fraction 0.5 --output-dir outputs/kalman_ml_decorrelated_tracks
```

The script reads all folders in the split, fits the same center
constant-acceleration curves as the motion-field script, groups samples by
`(folder, track_id)`, and greedily keeps a global subset with a lower score for
a simple ridge-linear predictor from configured motion features to `[ax, ay]`.
Selection uses per-track sufficient statistics, so candidate removals no longer
rebuild all sample arrays. Runtime is mostly controlled by
`--greedy-candidates`: lower values are faster and more approximate, while `0`
evaluates every remaining track at each removal step. The script writes a CSV
manifest and a fine-grained split text file with `folder,track_id` rows. Use
`--write-filtered-tracks` to also write per-folder filtered track files under
the output directory without modifying the dataset.

Metrics
- The trainer reports the learned model metrics, configured Kalman baseline
  metrics, and last-four extrapolation metrics in the same validation pass.
- Sweep configs generated by `scripts/generate_config_sweep.py` get
  `train.log_file: "{output_dir}/runs/{name}/train.log"` by default unless the
  sweep spec provides its own `train.log_file` template.
- `kalman_ade_center_px` and related `kalman_*` metrics are the real Kalman
  baseline.
- `last4_ade_center_px` and related `last4_*` metrics are the last-four
  linear extrapolator.
- Non-prefixed metrics are the image-conditioned residual model.

Inference Timing

On Windows, create the repository's Python 3.12 CUDA environment using the
[root Windows CUDA setup](../../README.md#cuda-setup-windows). That setup pins
the mutually compatible PyTorch, torchvision, and `triton-windows` versions
needed for compiled inference. Installing only `triton-windows` into the older
PyTorch 2.5 environment is insufficient because PyTorch 2.5 contains a known
Windows TorchInductor cache-renaming bug.

For a detailed description of the focused post-filter CUDA benchmark and
guidance for presenting its results at several levels of detail, see
[`INCREMENTAL_ML_OVERHEAD_BENCHMARK.md`](INCREMENTAL_ML_OVERHEAD_BENCHMARK.md).

Benchmark forecasting compute with warmed-up, pre-created device tensors:

```bash
python experiments/kalman_ml_forecasting/benchmark_inference.py --config path/to/config.yaml --device cpu --batch-size 1 --history-steps 12 --future-steps 40 --warmup 20 --iterations 100 --output-json outputs/timing.json
```

The timed region includes the complete history filtering and future rollout for
Kalman-only, and the complete backbone, feature fusion, and future rollout for
the learned path. Dataset reads, crop creation, and host-to-device copies are
excluded equally. The Kalman path uses the same configured runtime as training
and supports constant-velocity, constant-acceleration, and coupled filters, with
tensors created once on the selected device outside the timed region. CUDA is
synchronized around every measurement. Use the same
device, batch size, history/future step counts, warm-up, and iteration count for
comparisons; an ML checkpoint is optional because weights do not change the
compute graph (`--checkpoint`). Whether the script runs Kalman-only or ML, the
backbone type, representations, and spatial cutout are taken directly from the
normal `data`, `model`, and `kalman` config sections. The device is read from
`inference.device` (default `cuda`); `--device` remains available as a CLI
override.

Generate configurations for Kalman-only, ResNet-18 with a 64x64 cstr3 cutout,
and ResNet-18 with a 224x224 cstr3 cutout:

```bash
python scripts/generate_config_sweep.py --base-config experiments/kalman_ml_forecasting/configs/base.yaml --spec experiments/kalman_ml_forecasting/configs/inference_timing_sweep.yaml --output-dir outputs/kalman_ml_timing
```

Then run `outputs/kalman_ml_timing/run_all.sh` (or `run_all.ps1`). Each JSON
reports batch latency distribution, per-sample latency, throughput, tensor
sizes, and device metadata. Edit the ordinary `data.representations` and
`data.spatial_cutout.size_px` case overrides in the sweep spec to compare other
representations or crop sizes. Timing controls are command-line arguments in
the sweep's `command` field. The supplied cases use `inference.device: cpu` for
Kalman-only and `inference.device: cuda` for the ResNet models.

Extension points
- Add or remove branches with `data.representations`.
- Use `data.representations: []` to train a residual model without image/CNN
  inputs. This is valid when at least one learned feature source remains:
  `model.history_feature_mode` is `raw`/`relative`,
  `model.use_filter_state_features: true`, or `model.filter_covariance_features`
  is `diag`/`full`.
- If `data.representations: []`, `model.history_feature_mode: none`, and no
  filter state/covariance features are enabled, the trainer runs configured
  Kalman baseline-only evaluation, writes normal metrics/test JSON, and skips
  ML model training.
- Use grid-split render aliases such as `xt_my_10x10` as in object detection.
- Control MLP width/depth with `model.fusion_hidden_dim`,
  `model.fusion_layers`, `model.state_hidden_dim`, `model.state_layers`,
  `model.residual_hidden_dim`, and `model.residual_layers`. Set
  `fusion_layers: 0`, `state_layers: 0`, and `residual_layers: 0` for a
  linear-ish residual model over the selected features, flattened history,
  rollout state, and step `dt`.
- Set `model.history_feature_mode` to control the direct box-history feature
  passed to the learned residual head: `raw` uses normalized absolute boxes,
  `relative` subtracts the final history box before encoding, and `none`
  removes this history feature block entirely. The rollout state is still
  initialized from history according to `model.initial_state_source`.
- Set `model.predict_size_residuals: false` to learn only center acceleration
  residuals while leaving size dynamics at constant velocity.
- Set `model.initial_state_source: kalman_filter` to start the learned residual
  rollout from the configured Kalman filter's final history state instead of
  the default last-four linear-fit state.
- Set `model.rollout_transition: configured_kalman` to apply the configured 8-D
  Kalman transition at every future step before adding the learned acceleration
  residual. This makes a coupled generator the residual model's base dynamics.
  The backward-compatible default is `constant_velocity`.
- Set `model.use_filter_state_features: true` to append the configured Kalman
  filter's final history state to the CNN encoder features before image fusion.
  The residual rollout still starts from the last-four linear-fit state; the
  filter state is additional conditioning information unless
  `model.initial_state_source: kalman_filter` is also set.
- Set `model.filter_state_feature_mode` to control which filtered state entries
  are appended: `full`, `center_full` (`[cx, cy, vx, vy]`),
  `center_position`, `center_velocity`, or `velocities`.
- Set `model.filter_state_center_position_normalization: frame_centered` to map
  selected filter-state center positions from `[0, 1]` to `[-1, 1]`, so the
  frame center is `0` and the image borders are `-1`/`1`. This affects `cx/cy`
  inside modes such as `full`, `center_full`, and `center_position`; velocity
  entries and rollout state are unchanged. The default is `none`.
- Set `model.filter_covariance_features: diag` or `full` to append the Kalman
  history covariance diagonal or flattened covariance matrix to the fusion
  features. Covariance features use the same state subset selected by
  `model.filter_state_feature_mode`. The default is `none`.
- Tune `model.residual_scale` if residual accelerations are too aggressive early
  in training.

Linear-ish examples:

```yaml
data:
  representations: []
model:
  history_feature_mode: none
  use_filter_state_features: true
  filter_state_feature_mode: center_full
  filter_state_center_position_normalization: frame_centered
  fusion_layers: 0
  residual_layers: 0
```

```yaml
data:
  representations: []
model:
  history_feature_mode: raw
  state_layers: 0
  residual_layers: 0
```
