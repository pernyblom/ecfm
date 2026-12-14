# Protocol and reproduction

[Findings and heatmaps](README.md)

## Real recordings

The split comes from the Kalman experiment's canonical FRED manifests. Folder assignment, cleaned-track interpolation and anchor eligibility use the existing sampler. Seed 123 reserves 20% of training folders for validation. The dataset samples up to 24,000 training and 4,000 validation anchors with its usual split-specific seeds. There is no decorrelation or box augmentation. All formats use the same anchors.

The test view comes from the synthetic study. It includes the 25 recordings with existing cleaned tracks and the 22 with tracks produced from coordinates by the repository's cleaned-track script. Recording 187 uses event-frame timestamps. The [cohort audit](results/cohorts.csv) gives window counts, empty crops and median event counts. Each row includes a fresh indexed read at one anchor checked against the cached crop and all three base tensors. Evaluation retains empty event crops.

The task uses 12 observed boxes and 24 future boxes at nominal 30 Hz, with the original label times. Inputs are the trailing 100 ms of events ending at the last observed label, excluding the endpoint. The 64 x 64 crop is centered on the last box at native 1280 x 720 resolution. This follows the synthetic study's short lookback and keeps finer detail than the base YAML's half-resolution rendering. The fixed crop may truncate large UAVs and early motion trails. Counts in a crop also depend on clutter, contrast, projected area, occlusion and image motion.

| Input | Three channels | What is controlled |
|---|---|---|
| Log counts | Unsigned counts in three equal time bins, log(1 + count) / log(21) without clipping | Fixed mapping preserves absolute and relative counts |
| Binary stack | Same bins, one if occupied | Removes multiplicity within a pixel and bin |
| Peak counts | Same counts divided by the largest bin value in the entire crop | Preserves relative counts and loses global scale |
| CSTR3 fixed | Mean positive time, total count clipped at 20 and divided by 20, mean negative time | Adds count to CSTR2 |
| CSTR2 | The same two mean times with a zero middle channel | Matches network width and initialization |
| Time surface | Exponential recency of the latest positive, any, and negative event, decay time 33.33 ms | No explicit count |

The shared renderer produces unnormalized event stacks, CSTR3 fixed and time surfaces. CSTR uses the repository's 8-bit encoding. Base tensors are cached in float16 and converted to float32 for transforms and inference. The log and peak transforms are specific to this experiment. Peak normalization happens **inside** the crop, unlike the usual full-frame event stack. Binary and timestamp formats can still carry rate information through occupied area, polarity and timing.

## Forecast training

The repository model uses the base YAML's optimized constant-velocity Kalman filter, relative history, full filter-state features, ResNet18, nonlinear residual head and size prediction. The learned box-only model has the same history and filter features without an image branch. Fixed history states and covariances are cached. CUDA graphs replay the ordinary autoregressive residual training step. Three initializations (123, 456, 789) use matched batch orders across inputs. Training uses float32 with high matmul precision, 16 epochs, batches of 160, AdamW at 0.001, weight decay 0.0001, Smooth L1 with beta 0.05 and gradient norm cap 10. Each checkpoint minimizes validation loss over the 24 predicted boxes. No test score enters checkpoint selection.

Predictions average the three predicted boxes at each time before scoring. Center ADE averages Euclidean position errors over the horizon. FDE uses the last step. Both are in sensor pixels. Mean IoU averages per-frame intersection over union. Each window has equal weight unless explicitly grouped. Paired 95% intervals resample complete recordings with replacement 5,000 times, recomputing the window-weighted means. The bootstrap preserves overlapping windows, paired inputs and interventions. It conditions on the fitted models. The [seed table](results/seeds.csv) shows training variation separately. Comparisons are exploratory with pointwise intervals and no multiple-comparison adjustment.

## Real-event interventions

For computationally heavier interventions, a seeded sample of up to 384 windows per recording is used without replacement. The inputs and box state stay paired. A positive error change means the intervention made prediction worse. A large endpoint movement can have either sign of error change.

- Blank removes the image. This can put the network outside its training distribution.
- Count shuffle randomly permutes nonzero magnitudes within each stack bin or the CSTR count channel. This preserves support, count histograms and any separate time channels. It breaks spatial count patterns across the entire crop, including body and background.
- A cycling pixel has at least four consecutive-event polarity changes with gaps in (0, 2] ms at that pixel over 100 ms. Inside a centered circle of radius 0.55 times the geometric mean of box dimensions, clipped to 8-30 px, pair cycling with other active pixels by exact event count and 5 px radial band. Remove equal numbers from each stratum in separate passes. Keep windows with at least eight pairs. Counts and radii are controlled, while timing, polarity and spatial arrangement may differ. This is a rapid-cycling proxy. It can miss blade events and include non-blade events.
- The [interactive maps](results/heatmaps.html) remove one 8 x 8 patch every four pixels in both axes. Values are measured at 225 locations, with no interpolation. Removal zeros all encoded channels after normalization. Neither the Kalman history nor the other pixels change. The display scale clips at a selectable limit. The readouts retain the actual effects.

For each real recording the gallery chooses the sampled window closest to the 75th percentile of active target-region pixels. The three static examples use ranks 6, 24 and 42 by cycling pixel count. Synthetic examples span median, 80th and 95th percentile blade-only event counts in each airframe family. Selection uses inputs only.

The [agreement check](results/agreement.csv) recomputes the 47 real movement maps for each seed separately. For any two formats it takes the mean Pearson correlation across 225 corresponding patch locations for each of the six ordered pairs of different seeds, then averages over recordings. The reference averages within-format correlations for the two formats, using the same seed pairs. Bootstrap intervals use one observation per recording. All 47 examples had nonconstant maps. Correlations measure spatial similarity independent of mean and magnitude.

## Matched simulator interventions

Start from the 450 validation scenarios of the synthetic study's scale-calibrated V15 capture. Use label index 14 (zero-based) per trajectory and the same 12/24 box protocol. Replay 160 ms ending at the delayed label, retaining the final 100 ms. Render the target crop with two pixels of margin at 4,800 source frames/s. The renderer uses the calibrated target scale (0.66, 0.53), motion-dependent attitude and common rotor-rate multiplier, threshold variation, fixed pixel retention, 100 microsecond recovery and 180 microsecond nominal falling response. Temporal noise is disabled. Geometry is scaled using the complete target before hiding any parts.

Each scene supplies full UAV, body only (including motor housings), blades only, background only, a 0.73 rad initial phase offset, fixed hover rate, 0.8 and 1.2 times hover, and two swapped left/right assignments. The two leftmost projected hubs halfway through the window form one group. Their identities remain fixed as the UAV moves. The side experiment exchanges 0.8 and 1.2 across groups, preserving the sum of rates. The trajectory, camera, environment, initial phase except in the phase control, and sensor settings are held fixed. These are visual interventions, with no thrust feedback into the path.

The simulation is an interpretation test for real-trained models. Geometry, speeds, pose and sensor behavior are approximations. The path is replayed with interpolation and a 40 ms label delay, so the renderer can use points beyond the nominal box anchor. Simulated errors measure paired changes within this replay only. They are unsuitable for claims about real predictive utility of RPM.

A second run checks dependence on the training domain. It uses all 2,400 original V15 training scenes, with 320 held out for checkpoint selection after a seeded shuffle (1287). Each supplies five windows, indices 12 through 16. The same models, seeds and optimizer train on 10,400 windows with 1,600 validation windows. The 450 diagnostic scenes never enter this training or checkpoint selection. The archived training events used the V15 2,200 Hz region capture, while all counterfactual tests share the same 4,800 Hz renders. The smaller training budget and renderer differences preclude isolating domain as the only factor.

Direct removal compares the complete UAV with each part hidden. Occlusion, newly visible surfaces and nonlinear sensor response mean that part-only event streams do not add to the complete stream. As a secondary check, the two-part Shapley value averages each part's error benefit with the other part present and absent. The similar-change subset requires both removals to change at least 20 raw count units and their L1 changes to fall within a factor of two, summed over all pixels and three bins. The blade/body ratio divides mean endpoint movement on blade removal by mean movement on body removal. It is not a percentage of model attention. Simulation intervals resample scenes with all conditions together.

The replay heatmaps also offer local replacements. Each patch comes from a separately encoded view with blades or body hidden. Local composites can create boundaries and import normalization changes, especially when the peak count changes outside the patch. Use the complete rerenders for the quantitative removal comparison.

## Relative-speed tests

Two matched images come from the same scene. One task asks which has the higher common speed. The other asks which has the faster right group. Chance ordering is 50% and ties receive half credit. This paired test removes much appearance variation and is easier than estimating speed in an unknown single clip.

- The direct score sums channel activity (count channel only for CSTR3 fixed). The side score uses right minus left mass, assigning pixels to their nearest projected hub at mid-window. Hub locations are privileged simulator information. An ordering below 50% means that higher speed tends to reduce the score.
- The timing control uses raw microsecond events, known blade counts and the two candidate blade-pass frequencies. For each pixel and polarity it compares squared Fourier magnitude minus sample count, divided by sample count. It sums the difference across groups, signing by nearest moving hub for the side task.
- A separate ridge probe uses the concatenated 128-dimensional pooled outputs of three frozen encoders. In five scene folds it learns a direction from unit-normalized high-minus-low feature differences on four folds and tests the sign of the dot product on the fifth. The ridge penalty is 1. Both members stay together. The probe sees no hub positions. Intervals for these out-of-fold predictions hold the learned probes fixed.
- The final 96 scenes cross two rendering rates (4,800 and 9,600 Hz) with two falling responses (nominal 180 microseconds and instantaneous). These checks were added after seeing an inverse count trend in the first 105 scenes. They cannot establish the real camera's speed-response curve.

## Reproduce locally

Run from the repository root with the ECFM CUDA environment and the sibling UAVSim environment. Use a fresh output directory for changed datasets, transforms or training settings. The commands reuse complete per-recording files and completed fits. For the replays, first create the V15 scale-calibrated scenarios and proxy airframes using the [synthetic study](../../fred_synthetic_forecasting/README.md). Only scenarios, tracks, validation split and referenced assets are needed, not its event captures.

```powershell
$py = '.\.venv312\Scripts\python.exe'
$sim = '..\uav_control\.venv\Scripts\python.exe'
$m = 'experiments.kalman_ml_forecasting.focus'
$f = 'experiments/kalman_ml_forecasting/focus'
$o = 'outputs/kalman_focus'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -m "$m.prepare" --root D:/datasets/FRED --build-test-labels
& $py -m "$m.formats"
& $py -m "$m.audit"
& $py -m "$m.fit"
& $sim "$f/replay.py"
& $sim "$f/replay.py" --start 354 --rates-only --hz 9600 --dest "$o/fast"
& $sim "$f/replay.py" --start 354 --rates-only --off-us 0 --dest "$o/instant"
& $sim "$f/replay.py" --start 354 --rates-only --hz 9600 --off-us 0 --dest "$o/instant_fast"
& $py -m "$m.evaluate"
& $py -m "$m.rpm"
& $py -m "$m.sensor_check"
& $py -m "$m.summarize"
& $py -m "$m.heatmaps"
& $py -m "$m.agreement"
& $py -m "$m.figures"
& $py -m pytest -q tests/test_kalman_focus.py tests/test_kalman_ml_forecasting.py tests/test_fred_synthetic_forecasting.py
```

If the synthetic study's full label view is already available, replace `--build-test-labels` with `--test-labels outputs/fred_synthetic_forecasting/canonical_test/labels`. The measured run used that view for the supplemental 22 recordings. Checkpoints, event caches, window-level predictions and map arrays live under `outputs/kalman_focus`. The results directory beside this document contains the portable summaries and figures.

The additional synthetic training control requires the V15 training event captures. The transfer comparison also needs the archived V15 validation events. It reads the same 450 anchors and box histories used in the replays.

```powershell
& $py -m "$m.synthetic"
& $py -m "$m.fit" --out "$o/synthetic"
& $py -m "$m.evaluate" --mode replay --replay-root $o --out "$o/synthetic"
& $py -m "$m.rpm" --replay-root $o --out "$o/synthetic"
& $py -m "$m.summarize" --out "$o/synthetic" --simulation-only --report "$f/results/synthetic"
& $py -m "$m.transfer"
```
