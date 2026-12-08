# Synthetic FRED forecasting

The generator fits a motion prior to cleaned FRED tracks, samples new clips, and writes UAVSim scenes and FRED-format labels. Each scene varies the viewing angle, airframe, appearance, background, and camera motion. The event capture replays the sampled trajectories in UAVSim's Panda3D renderer and runs its contrast-threshold event camera. It saves indexed EVT3 and labels without exporting RGB. The replay models FRED's camera-relative 2D motion by driving the projected trajectory directly.

The default `--acceleration-prior fred` retains the position, velocity, and acceleration dependence estimated from FRED. Use `--acceleration-prior independent` to recombine each center position and velocity with another sampled trajectory's acceleration. Both modes use a visibility check. That check can induce residual correlations because independently drawn trajectories can exit the frame.

The [trail measurements](TRAILS.md) compare pixel recovery, source frame rate, visible propellers, and a slower photoreceptor response to falling light.

The [forecasting results](RESULTS.md) include scores against the same validation anchors from real FRED training folders.

## Generated datasets

The output directory contains the generated scenarios, FRED-format labels, indexed event files, and experiment configurations. The source split manifests record the FRED training folders that were eligible for each synthetic split.

| Dataset | Training / validation scenarios | Capture |
|---|---:|---|
| [FRED-prior box history](../../outputs/fred_synthetic_forecasting/synthetic_v3/generation.json) | 1,500 / 240 | Clean tracks and stock scenarios |
| [Calibrated stock airframes](../../outputs/fred_synthetic_forecasting/synthetic_v10_calibrated/generation.json) | 2,400 / 450 | All 100 ms forecast windows |
| [Fast-response procedural airframes](../../outputs/fred_synthetic_forecasting/synthetic_v13_motion_sensor/generation.json) | 2,400 / 450 | All 100 ms forecast windows |
| [Scale-calibrated procedural airframes](../../outputs/fred_synthetic_forecasting/synthetic_v15_scale_calibrated/generation.json) | 2,400 / 450 | All 100 ms forecast windows |
| [Scale-calibrated, with peripheral activity](../../outputs/fred_synthetic_forecasting/synthetic_v15_peripheral/background_activity.json) | 2,400 / 450 | All 100 ms forecast windows |
| [Peripheral activity and calibrated crop density](../../outputs/fred_synthetic_forecasting/synthetic_v15_balanced/background_activity.json) | 2,400 / 450 | All 100 ms forecast windows |
| [Continuous, retimed region export](../../outputs/fred_synthetic_forecasting/synthetic_v7_ret40/retiming.json) | 840 / 155 | Full clip event streams |

[Dataset file and timing checks](../../outputs/fred_synthetic_forecasting/dataset_verification.json)

Use the FRED-prior scenarios for box-only training. The fast-response procedural airframes gave the lowest error from a single synthetic dataset with a ResNet18 residual. The burst-thinned export gives the closest crop-count statistics. The best ensemble combines checkpoints trained on three synthetic captures. [Comparison and checkpoint paths](RESULTS.md)

## Reproduce the experiment

Run these commands from the ECFM repository root. The calibration and Kalman commands use the ECFM Python environment. The capture command uses the UAVSim environment. Choose a fresh output directory to repeat a completed run.

```powershell
$py = '.\.venv312\Scripts\python.exe'
$sim = '..\uav_control'
$simPy = "$sim\.venv\Scripts\python.exe"
$fred = 'D:\Datasets\FRED'
$out = 'outputs\fred_synthetic_forecasting'

& $py -m experiments.fred_synthetic_forecasting.study prepare --dataset $fred --output $out --name real_boxes
& $py -m experiments.fred_synthetic_forecasting.train --config "$out\real_boxes\config.yaml"

& $py -m experiments.fred_synthetic_forecasting.calibrate --config "$out\real_boxes\config.yaml" --output "$out\motion_v3.npz" --prototype-output "$out\replay_motion.npz" --prototype-dim 216 --length 54
& $py -m experiments.fred_synthetic_forecasting.generate --model "$out\replay_motion.npz" --method replay --simulator $sim --output "$out\synthetic_v3" --train 1500 --val 240 --seed 84433 --quantize-fraction .90 --annotation-noise 1.10 --motion-validation-fraction .19 --acceleration-prior fred --render-size 1280 720 --render-rate 120

& $py -m experiments.fred_synthetic_forecasting.study prepare --dataset "$out\synthetic_v3" --output $out --name synthetic_v3_boxes --synthetic
& $py -m experiments.fred_synthetic_forecasting.train --config "$out\synthetic_v3_boxes\config.yaml"

& $py -m experiments.fred_synthetic_forecasting.study prepare --dataset "$out\synthetic_v3" --output $out --name synthetic_v3_boxes_extended --synthetic --train-samples 25000 --epochs 26
& $py -m experiments.fred_synthetic_forecasting.train --config "$out\synthetic_v3_boxes_extended\config.yaml"
```

In the generation command, use a different output directory and pass `--acceleration-prior independent` to generate the same experiment with independent acceleration. The source split manifests in the generated dataset record which original training folders supplied motion for each synthetic split.

`--track-center-smoothing .09` optionally reduces frame-to-frame jitter in `cleaned_tracks.txt` while preserving the original annotation widths, heights, and quantized YOLO files.

```powershell
& $simPy -u experiments\fred_synthetic_forecasting\capture.py --dataset "$out\synthetic_v3" --workers 6 --split train --limit 840 --camera-motion-scale .12 --contrast-scale 2.1 --fred-density
& $simPy -u experiments\fred_synthetic_forecasting\capture.py --dataset "$out\synthetic_v3" --workers 6 --split val --limit 155 --camera-motion-scale .12 --contrast-scale 2.1 --fred-density

& $py -m experiments.fred_synthetic_forecasting.study prepare --dataset $fred --output $out --name real_events --events
& $py -m experiments.fred_synthetic_forecasting.train --config "$out\real_events\config.yaml"

& $py -m experiments.fred_synthetic_forecasting.study prepare --dataset "$out\synthetic_v3" --output $out --name synthetic_v3_events --synthetic --events --captured-only
& $py -m experiments.fred_synthetic_forecasting.train --config "$out\synthetic_v3_events\config.yaml"
```

The capture directory contains `events.raw`, its `events.raw.tmp_index` sidecar, and `capture.json` with the sensor and rendering settings. Completed captures can be reused. With `--captured-only`, the generated training configuration freezes each split to the scenarios whose event capture was complete when the command ran.

## High-rate target regions

The region exporter replays a sensor-aligned rectangle around the moving UAV at the original 1280 × 720 pixel scale. It merges the resulting events with the original background events outside that rectangle. Low-rate full-frame capture and high-rate target capture can therefore share the same camera pose and scene.

```powershell
& $simPy -u experiments\fred_synthetic_forecasting\refine_capture.py --base "$out\synthetic_v3" --output "$out\synthetic_v7_fitted_roi" --train 840 --val 155 --workers 4 --source-rate 1800 --recovery-us 100 --off-response-us 1000 --keep-pixel-bursts --fit-target-box
```

`--keep-pixel-bursts` changes the density calibration to retain whole pixel streams in the target region. `--fit-target-box` uses the limiting axis of the visual box to set target mesh scale. `--off-response-us` is the reference time constant at the illumination scale used by the approximate falling-response filter.

The label-clock view copies the FRED annotation files with a later timestamp and reuses the RAW and index files. Its benchmark input remains a causal event window on that clock.

```powershell
& $py -m experiments.fred_synthetic_forecasting.retime_labels --base "$out\synthetic_v7_fitted_roi" --output "$out\synthetic_v7_ret40" --delay-ms 40
```

## Forecasting windows from more scenes

The high-diversity capture uses 42 label frames per clip. Each clip supplies six forecast anchors. `--forecast-windows-only` renders all of their trailing 100 ms event windows and camera warm-up. The resulting raw files have complete event history for those anchors. The recorded interval in `capture.json` tells you where the files contain simulated activity.

```powershell
& $py -m experiments.fred_synthetic_forecasting.calibrate --config "$out\real_boxes\config.yaml" --output "$out\windowed_motion_mixture.npz" --prototype-output "$out\windowed_motion.npz" --prototype-dim 168 --length 42 --stride 2 --max-clips 80000
& $py -m experiments.fred_synthetic_forecasting.generate --model "$out\windowed_motion.npz" --method replay --simulator $sim --output "$out\synthetic_v8_windowed" --train 2400 --val 450 --seed 84433 --quantize-fraction .90 --annotation-noise 1.10 --motion-validation-fraction .19 --acceleration-prior fred --render-size 1280 720 --render-rate 120
& $simPy -u experiments\fred_synthetic_forecasting\capture.py --dataset "$out\synthetic_v8_windowed" --workers 5 --camera-motion-scale .28 --contrast-scale 2.1 --fred-density --density-profile broad --banking --recovery-us 100 --off-response-us 1000 --forecast-windows-only --region-source-rate 1200
```

The calibrated capture adds 40 ms to label timestamps, preserves a tighter visual target, and adjusts event density and camera movement. The capture still uses exactly the trailing 100 ms of events at each annotation anchor.

```powershell
& $py -m experiments.fred_synthetic_forecasting.generate --model "$out\windowed_motion.npz" --method replay --simulator $sim --output "$out\synthetic_v10_calibrated" --train 2400 --val 450 --seed 84433 --quantize-fraction .90 --annotation-noise 1.10 --motion-validation-fraction .19 --acceleration-prior fred --label-delay-ms 40 --render-size 1280 720 --render-rate 120
& $simPy -u experiments\fred_synthetic_forecasting\capture.py --dataset "$out\synthetic_v10_calibrated" --workers 5 --camera-motion-scale .38 --contrast-scale 2.1 --fred-density --density-profile calibrated --banking --recovery-us 100 --off-response-us 1000 --forecast-windows-only --region-source-rate 1500 --target-scale-xy .75 .62
```

For a matched airframe experiment, add `--airframe-family fred-like` to the calibrated generation command and choose a fresh output directory. With the same seed, this preserves the original sampled paths, event camera configuration and label tracks. The generator writes procedural UAVSim specs for five airframes inspired by the recorded UAVs. Propeller sizes and blade counts use manufacturer specifications. Body geometry, materials and hover speeds use approximate values. [FRED aircraft list](https://arxiv.org/html/2506.05163v1#S3.SSx2), [BETAFPV Air75](https://betafpv.com/products/air75-brushless-whoop-quadcopter), [DarwinFPV CineApe20 propellers](https://darwinfpv.com/products/darwinfpv-cineape20-2023-3-2-inch-propellers), [Ryze Tello EDU](https://www.ryzerobotics.com/tello-edu/specs), [DJI propeller dimensions](https://support.dji.com/help/content?customId=01700006559&lang=en&paperDocType=ARTICLE&re=US&spaceId=17)

The fast-response proxy capture uses a shorter OFF response, more variation in contrast thresholds, and a motion-dependent rotor rate. The reference recovery time stays at 100 µs.

```powershell
& $py -m experiments.fred_synthetic_forecasting.generate --model "$out\windowed_motion.npz" --method replay --simulator $sim --output "$out\synthetic_v13_motion_sensor" --train 2400 --val 450 --seed 84433 --quantize-fraction .90 --annotation-noise 1.10 --motion-validation-fraction .19 --acceleration-prior fred --airframe-family fred-like --label-delay-ms 40 --render-size 1280 720 --render-rate 120
& $simPy -u experiments\fred_synthetic_forecasting\capture.py --dataset "$out\synthetic_v13_motion_sensor" --workers 6 --camera-motion-scale .38 --contrast-scale 2.1 --contrast-spread .6 --temporal-noise .08 --fred-density --density-profile calibrated --motion-attitude --recovery-us 100 --off-response-us 180 --forecast-windows-only --region-source-rate 2200 --target-scale-xy .66 .53
```

For the scale-calibrated capture, use a fresh output directory and add `--on-contrast-scale 1.12 --size-contrast-slope .85` to the capture command. The new contrast slope uses the median apparent UAV width in each scene to improve the event-count distribution across different box sizes.

To train over multiple sensor and airframe configurations, `mix_capture --datasets ... --output ...` selects one available capture per trajectory by default. It checks the source split manifests, preserves the annotations and RAW streams for each capture, and writes the source mapping to `mixture.json`. The `--all-variants` option keeps every capture in its original motion split.

## Peripheral sensor activity

The default `event_stack` uses the full-frame peak before cropping. To model this normalization effect, the peripheral activity experiment adds low-volume, repeatedly firing points outside the target crops. Their firing rates are calibrated from the distribution of full-frame peaks outside real FRED training crops. Source capture events and annotation tracks remain available in the original dataset, and the variant uses the same lookback and horizon.

```powershell
& $py -m experiments.fred_synthetic_forecasting.audit --config "$out\real_events\config.yaml" --train --event-samples 400 --sensor-peaks --output "$out\audit_real_sensor_peaks.json"
& $py -m experiments.fred_synthetic_forecasting.background_activity --base "$out\synthetic_v10_calibrated" --output "$out\synthetic_v10_peripheral" --simulator $sim --real-peak-audit "$out\audit_real_sensor_peaks.json" --workers 4
```

For a closer match to target event counts, add `--match-target-density-from` with a synthetic training event audit and write to a fresh dataset. This matches the crop-count quantiles by thinning complete same-pixel bursts. Event times within retained bursts and the annotation tracks are preserved.

## Evaluation

Both modalities use 400 ms of annotated box history and 800 ms of forecast at 30 Hz. The event model adds one anchor-centered 64 × 64 crop of the default `event_stack` over the trailing 100 ms. Its channels are the three default time bins with combined polarity. The real validation split withholds 20% of the canonical training folders before fitting the motion generator or forecasting models. The canonical test split is unused.

The `study prepare` command accepts `--backbone small_cnn` or `--backbone event_stack_moments` for alternative encoders of the same event stack. To add an event branch to a box model, initialize the event configuration with `warm_start` and pass the resulting checkpoint to the training command. The new event weights start at zero in the fusion layer, so the initialized event model produces the same predictions as the box model.

An optional motion encoder learns the visible UAV position in the three time bins before residual forecasting. The simulator replay supplies its training targets. The input is still the default `event_stack`. The encoder is frozen during residual training. `--velocity-weight` adds supervision for the displacement between the first and newest bins. `--update-velocity` lets that displacement correct the forecast's starting velocity. `--freeze-box-branch` keeps the original box forecast fixed while learning the event-dependent correction.

```powershell
& $py -m experiments.fred_synthetic_forecasting.study prepare --dataset "$out\synthetic_v8_windowed" --output $out --name synthetic_v8_positions --synthetic --events --captured-only --epochs 14 --learning-rate .0006
& $py -m experiments.fred_synthetic_forecasting.fit_event_motion --boxes "$out\synthetic_v3_boxes_extended\best.pt" --events "$out\synthetic_v8_positions\config.yaml" --output "$out\synthetic_v8_positions\initial.pt" --resolved-config "$out\synthetic_v8_positions\physical.yaml" --convolutional
& $py -m experiments.fred_synthetic_forecasting.train --config "$out\synthetic_v8_positions\physical.yaml" --resume-checkpoint "$out\synthetic_v8_positions\initial.pt"
```

To compare learned models on a common validation set, pass the real configuration to `study score` or `study compare`. The latter pairs forecasts by anchor and resamples whole FRED folders for the confidence intervals.

```powershell
& $py -m experiments.fred_synthetic_forecasting.study compare --config "$out\real_boxes\config.yaml" --checkpoints "$out\real_boxes\best.pt" "$out\synthetic_v3_boxes\best.pt" --output "$out\paired_boxes.json"
& $py -m experiments.fred_synthetic_forecasting.study compare --config "$out\real_events\config.yaml" --checkpoints "$out\real_events\best.pt" "$out\synthetic_v3_events\best.pt" --zero-event-ablation --output "$out\paired_events.json"
& $py -m experiments.fred_synthetic_forecasting.audit --config "$out\real_events\config.yaml" --output "$out\audit_real_val_events.json" --event-samples 420
```

Add `--event-interventions` to the comparison to test the activity near the path, the surrounding scene, and the ordering of the three bins. The ablation intervals resample complete validation folders.

Use `--ensemble 1 2` to evaluate the mean predicted box from the first two checkpoints. Repeat the flag to compare several equally weighted ensembles on the same anchors. The zero-event comparison removes events from every member of an ensemble at once.

Use `--horizon-curve` to report center error at every forecast step.

```powershell
& $py -m experiments.fred_synthetic_forecasting.study compare --config "$out\real_events\config.yaml" --checkpoints "$out\synthetic_v15_peripheral_warm\best.pt" "$out\synthetic_v8_positions\best.pt" "$out\synthetic_v10_events_compact\best.pt" --ensemble 1 2 3 --zero-event-ablation --horizon-curve --output "$out\synthetic_event_ensemble.json"
```

## Training window overlap

`sampling` fixes the number of training windows and varies the number of replay clips. Every clip has 42 annotations at 30 Hz and six eligible forecast anchors. The `dense` arm draws five anchors per clip. The `spaced` arm takes the earliest and latest eligible anchors, 166.7 ms apart. The `single` arm uses one anchor per clip with positions balanced across the six offsets. An optional `balanced_pairs` arm uses two anchors 100 ms apart and balances the start positions across the cohort.

The arms use nested shuffled clip cohorts. They share the same 450 synthetic validation clips for checkpoint selection and the same real FRED holdout for transfer evaluation. Set `--cohort-seed` to repeat the clip selection and `--seed` to control model training. The preparer writes the exact training anchors and overlap counts beside each configuration.

```powershell
$v13 = "$out\synthetic_v13_motion_sensor"
$template = "$out\synthetic_v13_events_warm"
$runs = "$out\sampling"
& $py -m experiments.fred_synthetic_forecasting.sampling --dataset $v13 --template "$template\config.yaml" --val-split "$template\val.txt" --output $runs --modality events --windows 2400 --captured-only
& $py -m experiments.kalman_ml_forecasting.train --config "$runs\events_2400_dense_s123\config.yaml" --resume-checkpoint "$template\initial.pt"
& $py -m experiments.kalman_ml_forecasting.train --config "$runs\events_2400_spaced_s123\config.yaml" --resume-checkpoint "$template\initial.pt"
& $py -m experiments.kalman_ml_forecasting.train --config "$runs\events_2400_single_s123\config.yaml" --resume-checkpoint "$template\initial.pt"
& $py -m experiments.fred_synthetic_forecasting.study compare --config "$out\real_events\config.yaml" --checkpoints "$runs\events_2400_dense_s123\best.pt" "$runs\events_2400_spaced_s123\best.pt" "$runs\events_2400_single_s123\best.pt" --zero-event-ablation --horizon-curve --output "$runs\events_2400_s123_real.json"
```

For the full box comparison, generate a 12,000-clip continuation (`$master`) with the V13 generation settings and `--first-id 20000 --train 12000 --val 1`. Reuse the initial 2,400 training captures and 450 validation captures with `sampling --dataset $master --reuse-reference $v13`. The two-anchor and one-anchor arms then have 6,000 and 12,000 clips. Prepare with `--dataset $master --val-split "$master\dataset_splits\val.txt" --modality boxes --windows 12000` and train each box configuration from scratch.

For the larger event comparison, run the V13 capture command on `$master` with `--split train --limit 3600` to capture the next 1,200 clips. Prepare event configs with `--windows 3600 --captured-only`. The three arms reuse the event sensor settings and warm-start checkpoint from the 2,400-window run. With the same captures, `--windows 7200 --arms dense spaced --captured-only` compares 1,440 clips with five windows each against 3,600 clips with two windows each.

To add the one-window arm at 7,200 windows, resume capture with `--split train --limit 7200` and prepare with `--windows 7200 --clip-limit 7200 --arms single --captured-only`. The clip limit fixes the candidate pool while later clips are being rendered. For the full event comparison, resume capture with `--split train --limit 12000` and prepare all three arms with `--windows 12000 --clip-limit 12000 --captured-only`. Use a separate output directory for matched warm-start box runs at 12,000 windows to keep the from-scratch comparison available.

`study compare --pair 1 2` reports checkpoint 2 minus checkpoint 1 on each validation metric. Repeat `--repeat-mean 1 4 7` with a group of checkpoints per sampling arm to average repeated-fit errors and bootstrap their difference across validation folders.

The holdout contains 2,400 forecast anchors from 19 real FRED recordings. Checkpoint selection uses the 450 synthetic validation clips. The 12,000-window box models train from scratch. The smaller box comparisons and the event comparisons start from the same pretrained box weights. Event models use the default 100 ms stack.

On the 12,000-window box runs, one window per clip reduces the mean 800 ms center error by 4.72 px relative to five windows per clip (95% paired folder bootstrap interval 2.94 to 6.61 px). It also improves on two windows per clip by 2.59 px (0.72 to 4.57 px). Balancing the offsets of the two-window arm at 100 ms separation gives 85.70 px, compared with 86.16 px for 166.7 ms separation.

The full box experiment uses 97,600 distinct synthetic box frames in the five-window arm and 432,000 in the one-window arm. The source-motion audit counts 82,354 and 213,060 distinct FRED annotation frames in the replay donors. It counts donor frames within recordings and track IDs, so repeated donor intervals contribute to the union once.

The table gives mean 800 ms center error in pixels on the common real FRED holdout.

| Training inputs | Windows per fit | Fits per arm | Five windows per clip | Two windows per clip | One window per clip |
|---|---:|---:|---:|---:|---:|
| Boxes | 2,400 | 3 | 84.54 | 81.41 | 82.14 |
| Boxes and events | 2,400 | 3 | 84.97 | 84.26 | 83.81 |
| Boxes | 3,600 | 2 | 83.93 | 80.90 | 81.38 |
| Boxes and events | 3,600 | 2 | 85.20 | 81.44 | 81.50 |
| Boxes | 7,200 | 3 | 83.55 | 80.02 | 78.89 |
| Boxes and events | 7,200 | 3 | 84.98 | 80.52 | 80.89 |
| Boxes | 12,000 | 3 | 88.29 | 86.16 | 83.57 |

The two-window event arm improves on the five-window event arm by 3.75 px at 3,600 windows (95% paired folder bootstrap interval 1.42 to 5.98 px). The one-window arm gives a similar mean at this budget. At 2,400 windows the event differences are smaller and vary across fits.

At 7,200 windows, increasing the clip count from 1,440 to 3,600 reduces error in all three event fits. The mean reduction is 4.46 px (95% interval 2.92 to 6.22 px). Training the matched box models on the same window selections gives a 3.53 px reduction (1.70 to 5.29 px). In the two-window arm, adding events changes error by +0.51 px (95% interval −1.87 to +3.01 px).

Increasing the clip count again from 3,600 to 7,200 changes the event model's error by +0.36 px (95% paired interval −0.80 to +1.95 px). The one-window arm keeps the FRED-style motion prior and V13 capture settings. Its manifests, paired scores and capture checks are in `outputs/fred_synthetic_forecasting/sampling/full_budget`.

Run manifests, checkpoints and paired comparisons are in `outputs/fred_synthetic_forecasting/sampling`. The common holdout is recorded in `validation_anchors.json`. Source-window coverage for the first fit is recorded in `provenance.json`.

## Airframe geometry variation

`geometry_study` prepares four matched versions of the V13 replay clips. The `control` rerenders the original aircraft. The `body` version varies shell dimensions and shape, camera dimensions, arm thickness, and guard thickness. The `propeller` version varies blade radius, chord, and thickness within the rotor clearance. The `both` version applies the same two independent draws together. The original mesh defines the reference projection in all four renders, so the pose and rotation schedules stay tied to the same replay.

Prepare and capture the control before preparing each variant. This gives the variant generator the original mesh projection recorded in each `capture.json`. The 120-clip pilot uses the same IDs in all four arms and samples across width and speed groups.

```powershell
$master = "$out\sampling_master"
$geometry = "$out\geometry_study"
& $py -m experiments.fred_synthetic_forecasting.geometry_study --source $master --output $geometry --arm control --pilot-only
$pilot = @(Get-Content "$geometry\pilot.txt")
# Run the V13 capture command with --dataset "$geometry\control" --ids $pilot.
& $py -m experiments.fred_synthetic_forecasting.geometry_study --source $master --output $geometry --arm both --pilot-only
# Repeat for body and propeller. Run the V13 capture command on each variant with --ids $pilot.
```

For the full comparison, omit `--pilot-only` and capture the control and each variant using `--split train`. Use the 7,200-window, two-per-clip configurations with `data.events_root` pointed at the chosen geometry arm. The label root, anchor files, synthetic validation captures, ResNet-18 warm start and real FRED holdout are shared by all arms.

The `soft_blades` arm uses the geometry from `both` and lowers rendered blade opacity for small apparent targets. It approximates the reduced contrast of unresolved blades. Its alpha value is recorded with each capture.

## Ensemble training-set size

The three-member sweep reuses the scale-calibrated peripheral ResNet18, V8 spatial encoder, and calibrated stock compact CNN. It retrains each member from its original initialization, including the frozen spatial encoder, and averages the three predicted boxes equally. All sizes use the default 100 ms `event_stack`, a 400 ms box history, and a forecast of 24 steps at 30 Hz.

Use the V8 replay generation command above with `--train 7200 --val 1 --first-id 40000` and write to `$out\ensemble_scaling\stock_replay`. Keep the original seed and FRED acceleration prior. `ensemble_scaling scenarios --member spatial|compact|resnet` prepares the last 4,800 trajectories in each member's capture format. Use the V8 settings for `datasets/spatial`, V10 for `datasets/compact`, and the scale-calibrated proxy settings for `datasets/resnet_base`. Capture the first 2,400 clips to extend the ensemble to 24,000 windows per member and all 4,800 clips to reach 36,000. For ResNet18, run `ensemble_scaling peripheral --member resnet --budget 24000|36000` after capture to add the same peripheral sensor model used by the original ensemble.

Run `ensemble_scaling runs --member <member> --budget <12000|24000|36000>` to write fit configurations for seeds 123, 321, and 725. Every larger cohort includes the same 12,000 archived training anchors and adds five windows per new clip. Checkpoint selection uses the archived synthetic validation recordings. For the matched-update comparison, choose the best synthetic validation checkpoint among the first 8 ResNet18, 7 spatial, and 6 compact epochs at 24,000 windows. These limits give each model within eight optimizer updates of its full 12,000-window schedule.

Evaluate the final-epoch checkpoints at 24,000 and 36,000 windows alongside the validation-selected checkpoints to measure the effect of running the full schedule. In `study compare`, ensemble indices follow the individual checkpoint indices. Pass those indices to `--repeat-mean` to average ensemble errors across seeds. Use `--repeat-pair` with the one-based repeated-fit groups to compute a paired recording-bootstrap interval between budgets or training schedules.
