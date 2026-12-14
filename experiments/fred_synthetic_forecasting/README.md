# Synthetic FRED forecasting

The generator fits a motion prior to cleaned FRED tracks, samples new clips, and writes UAVSim scenes and FRED-format labels. Each scene varies the viewing angle, airframe, appearance, background, and camera motion. The event capture replays the sampled trajectories in UAVSim's Panda3D renderer and runs its contrast-threshold event camera. It saves indexed EVT3 and labels without exporting RGB. The replay models FRED's camera-relative 2D motion by driving the projected trajectory directly.

The default `--acceleration-prior fred` retains the position, velocity, and acceleration dependence estimated from FRED. Use `--acceleration-prior independent` to recombine each center position and velocity with another sampled trajectory's acceleration. Both modes use a visibility check. That check can induce residual correlations because independently drawn trajectories can exit the frame.

The [trail measurements](TRAILS.md) compare pixel recovery, source frame rate, visible propellers, and a slower photoreceptor response to falling light.

The [36,000-window ensemble](#reproduce-the-36000-window-ensemble) reached **67.63 px** center FDE at 800 ms on the canonical FRED test split, versus **65.17 px** for the three real-trained counterparts and **71.30 px** for the archived 12,000-window synthetic ensemble. The synthetic-to-real gap was **2.47 px** with a paired 95% recording-bootstrap interval of **1.50–3.41 px**. [Validation and test results](RESULTS.md)

[How the experiment converged](RESULTS.md#how-the-experiment-converged) · [Inspect and play training clips](#play-back-the-final-training-clips)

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

The best synthetic standalone checkpoint family on the canonical test split was the 36,000-window ResNet18 trained on the scale-calibrated peripheral capture. The burst-thinned export gives the closest crop-count statistics in the audit. The 36,000-window ensemble combines the peripheral ResNet18 with the V8 spatial encoder and the V10 compact CNN. [Comparison and checkpoint paths](RESULTS.md#canonical-fred-test-split)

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

Both modalities use 400 ms of annotated box history and 800 ms of forecast at 30 Hz. The event model adds one anchor-centered 64 × 64 crop of the default `event_stack` over the trailing 100 ms. Its channels are the three default time bins with combined polarity. The real validation split withholds 20% of the canonical training folders before fitting the motion generator or forecasting models. The learning-curve and calibration results use this validation split. The canonical test benchmark evaluates the frozen models after checkpoint selection.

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

## Reproduce the 36,000-window ensemble

Each member gets 36,000 forecasting windows from 7,200 replay clips, using its own capture recipe. The three recipes reuse the underlying clip cohort. Together, they expose the forecasters to different airframes, event counts, annotation clocks and sensor responses. At inference each member receives the same real FRED event stack and box history. The three predicted boxes are averaged with equal weights at each forecast step. [Frozen test checkpoint plan](../../outputs/fred_synthetic_forecasting/canonical_test/checkpoint_plan.json)

### Recording and training splits

| Split | Recorded policy |
|---|---|
| Canonical FRED | 184 training-list recordings and 47 disjoint test recordings. |
| Real model development | Folder-level split with `eval_fraction: 0.2` and seed `123` reserves 37 recordings for validation and leaves 147 in the fitting list. Usable cleaned tracks come from 89 fitting recordings. The held-out benchmark has 2,400 anchors from 19 usable validation recordings. |
| Simulator donor pools | Within the 89 recordings in the calibrated replay package, `--motion-validation-fraction .19` and generation seed `84433` reserve 17 for synthetic validation trajectories. The other 72 supply synthetic training. This partition controls donor sampling. The shared motion basis and normalization are fitted before this secondary partition, using the real fitting split. The 54-frame box warm-start package uses the same donor partition. |
| Archived synthetic clips | IDs `10000–12399` train and `12400–12849` validate for each of the three event recipes. Every budget uses these same 450 validation clips for checkpoint selection, with a cap of 2,400 validation anchors per member. |
| Scaling continuation | Generate 7,200 train proposals from ID `40000`. Retain `42400–47199` so the final cohort combines the archived 2,400 clips and 4,800 additional clips. The one validation proposal from this generation is outside the evaluation cohort. |
| Canonical FRED test | 101,937 common forecast anchors from 47 recordings, with checkpoints frozen after validation. The full benchmark also reports the existing-track and coordinate-track cohorts separately. |

Every 42-frame event clip supplies six eligible anchors at label indices 11 through 16, counting from zero. The archived configurations sample 12,000 of the 14,400 eligible windows with dataset seed `123`. The sweep preserves those exact anchors in its explicit JSON manifests. The new clips contribute five anchors each. `select_anchors` assigns the omitted offset once over all 4,800 new clips with cohort seed `62109`, and the smaller budget takes a prefix of those clips. The three members use the same frame indices with their respective annotation delays. The `cohorts/<member>_<budget>/train.txt` and `anchors.json` files together define the fitting set. The capture directories also have train lists for rendering the continuation. [Archive anchor example](../../outputs/fred_synthetic_forecasting/ensemble_scaling/cohorts/resnet_12000/anchors.json) · [36,000-window anchor example](../../outputs/fred_synthetic_forecasting/ensemble_scaling/cohorts/resnet_36000/anchors.json) · [Replay provenance](../../outputs/fred_synthetic_forecasting/ensemble_scaling/replay_provenance.json)

| Forecast windows per member | Synthetic training clips | Unique source FRED tracks |
|---:|---:|---:|
| 12,000 | 2,400 | 844 |
| 24,000 | 4,800 | 1,098 |
| 36,000 | 7,200 | 1,225 |

A source FRED track can provide several replay windows. The 36,000-window cohort uses 6,821 distinct donor windows and the same 72 donor recordings as the smaller cohorts. [Donor coverage](../../outputs/fred_synthetic_forecasting/ensemble_scaling/donor_coverage.json) · [Training donor manifest](../../outputs/fred_synthetic_forecasting/synthetic_v8_windowed/dataset_splits/train_motion_sources.txt) · [Validation donor manifest](../../outputs/fred_synthetic_forecasting/synthetic_v8_windowed/dataset_splits/val_motion_sources.txt)

The real ResNet18's 12,000 sampled windows cover 1,774 tracks in 89 recordings. For adjacent selected anchors on each track, the median gap is 466.7 ms and 14.5% of pairs share time in their trailing 100 ms event windows. The equivalent synthetic ResNet18 counts use neighboring anchors within a replay clip. The median gap is 33.3 ms at both 12,000 and 36,000 windows, and 98.5% and 99.5% of adjacent pairs overlap, respectively. The larger cohort increases trajectory coverage while retaining densely sampled windows within clips. [Real train configuration](../../outputs/fred_synthetic_forecasting/real_events_warm_matched/config.yaml) · [Synthetic cohort manifests](../../outputs/fred_synthetic_forecasting/ensemble_scaling/cohorts/)

### Motion calibration and scenario settings

The event recipes use `windowed_motion.npz`, calibrated from 80,000 windows of 42 consecutive FRED labels at 30 Hz with a stride of two labels and fit seed `4321`. The trajectory basis preserves all 168 coordinates of the window in normalized center and log-size space. The common box warm start uses the earlier `replay_motion.npz` package with 55,000 windows of 54 labels, stride three, seed `4321` and 216 coordinates. [42-frame calibration record](../../outputs/fred_synthetic_forecasting/windowed_motion.json) · [54-frame calibration record](../../outputs/fred_synthetic_forecasting/replay_motion.json)

| Generator setting | Value used |
|---|---|
| Sampling | `--method replay --seed 84433 --dispersion 1.0 --annotation-noise 1.10` |
| Motion dependence | `--acceleration-prior fred` retains the FRED joint motion structure. `--acceleration-prior independent` recombines candidate acceleration histories with independently drawn center positions and velocities before the visibility check. |
| Source pool partition | `--motion-validation-fraction .19` |
| Labels | 30 Hz, `--quantize-fraction .90` for a 7 px annotation grid, `--track-center-smoothing 0`. The spatial recipe uses a 0 ms clock shift. The compact and ResNet18 recipes use a fixed +40 ms label shift with jitter standard deviation 0 ms. |
| Render geometry | `--render-size 1280 720 --render-rate 120`, observer gimbal view, simulation time step `.002` s. |
| Observer pose | Field of view uniform over 46–70°, observer height 4–12 m, sky pitch 9–24° and all other pitch angles −12–4°. |
| Background | Sky, meadow, buildings and trees with probabilities .27, .33, .24 and .16. Mountain sunset panorama probability .32, otherwise Nordic meadow. Panorama rotation 0–360° and time of day 8.5–15.5 h. |
| Camera and target motion | Camera-rate draw `[.15, 2, 7, 13]` degrees/s with probabilities `[.19, .23, .42, .16]`, plus sampled camera phase. Target yaw uniform over −180–180° and yaw rate drawn from a zero-centered normal with standard deviation 42 degrees/s. The renderer scales the camera motion for each capture recipe. |
| Background objects and appearance | Building and tree scenes get five procedural objects, with 52–85 m forward positions, nominal lateral spacing 23 m with ±4 m jitter, scale .8–1.8 and yaw −30–30°. Target RGB body color components sample .06–.48. |
| Base event sensor draws | Positive and negative log-contrast thresholds sampled from .14–.25 and .15–.26 respectively, with per-pixel threshold standard deviation .015. Each replay has a sensor seed and the capture applies the recipe-specific gains below. |

Replay splits the donor annotation into a smooth visual path and an observation component. The generator applies a time warp with uniform coefficients ±.041 and ±.035, camera-relative drift with standard deviation `.0035`, center scaling with standard deviation `.05` about one, center offsets with standard deviations `.008` and `.015`, and log-size offsets with standard deviation `.045`. It adds the donor annotation variation back with a uniform multiplier `.72–1.35` times `annotation_noise`, adds `.45 × annotation_noise` px center jitter, and mirrors horizontally with probability .12. The visibility check bounds the clip and clips the box corners to the image. Training boxes come from those replay labels and retain their sampled FRED-like extent. The rendered target follows a separate smoothed projection with the size multipliers in the capture table. Each scenario YAML records the sampled pose, physical path, airframe, seed, thresholds and label clock. [Replay sampling code](calibrate.py#L170) · [Scene and label generation](generate.py#L45) · [Saved continuation settings](../../outputs/fred_synthetic_forecasting/ensemble_scaling/stock_replay/generation.json)

The stock choices are `quad_compact`, `quad_x`, `quad_heavy_lift`, `quad_racer_5in` and `quad_plus`, with nominal spans `.36, .50, .90, .25, .50` m. The ResNet18 uses the corresponding FRED-style proxy in the same choice order. The continuation applies this mapping to each already sampled stock scene, updates the nominal span and initial depth, and shares its path, background and sensor draws across recipes. The procedural models and their propeller geometry, approximate rotor speeds, guards and materials are specified in the generator and its emitted vehicle YAMLs. [Proxy definitions](airframes.py) · [Saved proxy specifications](../../outputs/fred_synthetic_forecasting/synthetic_v15_scale_calibrated/airframes/)

### Capture recipes by ensemble member

| Capture setting | ResNet18 · V15 peripheral | Spatial · V8 | Compact CNN · V10 |
|---|---|---|---|
| Archived dataset | `synthetic_v15_peripheral` | `synthetic_v8_windowed` | `synthetic_v10_calibrated` |
| Airframes | FRED-style proxies | Stock | Stock |
| Annotation shift | +40 ms | 0 ms | +40 ms |
| Full-frame / target-region render rate | 120 / 2,200 Hz | 120 / 1,200 Hz | 120 / 1,500 Hz |
| Camera motion multiplier | .38 | .28 | .38 |
| Contrast multiplier / log spread | 2.1 / .6 | 2.1 / 0 | 2.1 / 0 |
| Extra ON multiplier / size contrast slope | 1.12 / .85 | 1 / 0 | 1 / 0 |
| Density profile | `calibrated` | `broad` | `calibrated` |
| Pixel recovery / falling-light response | 100 / 180 µs | 100 / 1,000 µs | 100 / 1,000 µs |
| Temporal noise rate | .08 Hz | 0 Hz | 0 Hz |
| Attitude and rotor schedule | `--motion-attitude` | `--banking` | `--banking` |
| Projected target multiplier X / Y | .66 / .53 | 1 / 1 | .75 / .62 |
| Added peripheral activity | Sparse repeating points | Off | Off |

All three captures use `--fred-density`, `--forecast-windows-only`, unit spatial sampling and zero synthetic optical blur. The target rectangle is the union of projected target centers padded by `.80 × box size + 12 px` on each side and clipped to the sensor. The high-rate render uses the original sensor pixel scale and replaces the full-frame events within its rectangle. Region density thinning preserves pixel bursts. The capture interval is 240–566.67 ms on the unshifted clock or 280–606.67 ms on the shifted clock, covering the complete 100 ms event windows and camera warm-up. Exports contain `Event/events.raw`, `events.raw.tmp_index`, `capture.json`, `Event_YOLO`, and `cleaned_tracks.txt`. [Capture implementation](capture.py#L363) · [Verified capture settings](../../outputs/fred_synthetic_forecasting/ensemble_scaling/verified_36000.json)

The `broad` and `calibrated` profiles both draw scene-level foreground and background retention. Their ON threshold factors are 1.55 and 1.35 respectively, and the calibrated profile further scales foreground retention by 3.2 and background retention by 1.8 before capping at one. For V15, contrast spread multiplies thresholds by a clipped log-normal draw in [.28, 2.5]. Its scale adjustment is `(45 / median target width in pixels)^.85` clipped to [.43, 1.8]. The peripheral pass uses seed `176114` and peak-count knots `[2.25, 5, 14, 62, 99.2]` from a 400-window audit of real FRED fitting data. It adds one to three repeating points at previously unoccupied locations outside the crop envelope across the path. This recipe uses the peripheral pass with the original target stream preserved. [Archived peripheral settings](../../outputs/fred_synthetic_forecasting/synthetic_v15_peripheral/background_activity.json) · [Real peak audit](../../outputs/fred_synthetic_forecasting/audit_real_sensor_peaks.json) · [Peripheral event generator](background_activity.py#L18)

### Forecast model and ensemble

The box-only and event forecasters use the same constant-velocity (CV) Kalman filter and learned residual architecture. At the anchor, the filter estimates normalized box center, size and their four rates from observed boxes. At each future step the residual network predicts center and size acceleration. The rollout adds half of that acceleration times the squared step to the CV box, and acceleration times the step to its rates. Each step uses the previous predicted state. The model uses relative history features, a full Kalman state with frame-centered position, and fusion, state and residual MLPs with widths and depths of 256 × 1, 128 × 2 and 256 × 2 respectively. The residual scale is 1. Covariance features and direct event-based initialization of velocity are disabled. [Forecast implementation](../kalman_ml_forecasting/models/kalman_residual.py)

Each sample contains 12 box observations including the anchor and 24 future boxes. At 30 Hz the forecast reaches 800 ms and adjacent observations are 33⅓ ms apart. Event models use only the single trailing interval [anchor − 100 ms, anchor), split into three equal time bins. ON and OFF events are counted together. The stack is normalized by its full-sensor peak across all three bins, resized from 1280 × 720 to 640 × 360, then cropped to an anchor-centered 64 × 64 with zero padding. The crop has no additional count normalization. The dataset uses cleaned tracks with `Event_YOLO` timestamps in microseconds, a minimum track duration of 1,200 ms and a 5 ms label tolerance. Synthetic clock alignment is `none` and real clock alignment is `auto`. One stack enters the forecaster per anchor. The configured temporal GRU is inactive because the experiment does not use a sequence of stacks. [Resolved training data and model configuration](../../outputs/fred_synthetic_forecasting/ensemble_scaling/runs/resnet_36000_s123/config.yaml)

| Member | Event encoder and features | Trainable parameters in forecaster | Residual fit LR / max epochs | Selected epoch at 36,000, in seed order |
|---|---|---:|---|---|
| ResNet18 | Randomly initialized ResNet18, pooled final stage and 128-feature projection | 11,469,252 | .0006 / 16 | 3, 4, 7 |
| Spatial | Frozen `event_stack_position`, six crop-relative coordinates | 195,844 plus 16,899 frozen | .0006 / 14 | 9, 4, 7 |
| Compact | Three stride-two 3 × 3 convolution blocks with 24, 48 and 96 channels, batch normalization and ReLU, then global pooling and a 96-feature projection | 281,188 | .0004 / 12 | 4, 6, 8 |

The box-only variant has no spatial encoder because its representation list is empty. The spatial member shares its box-history branch and uses an additional frozen, shallow event CNN. It average-pools by two, log-compresses event counts relative to the sample peak, applies convolutions with 3 → 24 → 24 → 3 channels and 5, 5 and 3 pixel kernels, then uses a softmax over pixels in each bin. The position readout combines the learned score with log activity and a center prior of width .7 in normalized crop coordinates. It returns an (x, y) pair per bin and zeros for an empty stack. These six values enter the learned residual alongside the box history and Kalman state. The real spatial counterpart uses the same encoder architecture with separately fitted weights. [Position encoder implementation](../kalman_ml_forecasting/models/event_stack_moments.py) · [Resolved synthetic spatial configuration](../../outputs/fred_synthetic_forecasting/synthetic_v8_positions/physical.yaml) · [Resolved real spatial configuration](../../outputs/fred_synthetic_forecasting/real_events_positions/physical.yaml)

The synthetic spatial CNN is first supervised on the visible center at each bin midpoint, about 83⅓, 50 and 16⅔ ms before the anchor. Its target comes from the smoothed V8 rendered trajectory with newest-to-oldest smoothing weights [11, 3, 2] / 16. Position fitting uses the archived 12,000 V8 event windows, seed 123, eight epochs, batch size 128, AdamW with LR .002 and Smooth L1 with beta .15. It uses horizontal reflections with probability .5, per-channel gain sampled from [.65, 1.35], and sparse background noise with per-element probability .008. The velocity loss is disabled. The pre-fit stage writes `physical.yaml` and `initial.pt`, which fix the encoder used at all three residual-training budgets. [Spatial pre-fit code](fit_event_motion.py)

All three synthetic members initialize the shared weights from the same `synthetic_v3_boxes_extended/best.pt`. The box model was trained on 25,000 windows from 1,500 clips, with 240 synthetic validation clips, batch size 128, LR .001, and up to 26 epochs. Validation selected epoch 10. During migration, the shared weights are copied and the new event-feature columns in the fusion layer start at zero. Shared weights remain trainable during residual fitting. The real ResNet18 starts from the 25,000-window real box model. The real spatial and compact members start from the 12,000-window real box model. Each real event member then trains on 12,000 real event windows. [Warm-start code](warm_start.py) · [Synthetic box warm-start configuration](../../outputs/fred_synthetic_forecasting/synthetic_v3_boxes_extended/config.yaml)

Residual fitting uses AdamW with weight decay .0001, Smooth L1 with beta .05 on normalized boxes, residual L2 weight 0, gradient norm clip 10, batch size 64 and no gradient accumulation. The fits use CUDA, high float32 matrix-multiplication precision and three dataloader workers. Box augmentation and motion decorrelation are disabled. The common dataset seed is 123 and the three fit seeds are 123, 321 and 725. Select the epoch with the lowest synthetic validation center FDE. The 24,000-window matched-update variant restricts that search to epochs 1–8 for ResNet18, 1–7 for spatial and 1–6 for compact, approximately matching the update budgets of the 12,000-window fits.

The CV filter settings are identical across the final synthetic members and their real counterparts. The saved acceleration noise entries are included here for configuration parity. The CV state uses position, size and their first derivatives.

~~~yaml
kalman:
  enabled: true
  motion_model: constant_velocity
  initial_pos_std: 9.6178901e-06
  initial_size_std: 0.020246828
  initial_vel_std: 0.0004936771
  initial_accel_std: 1.0
  initial_size_accel_std: 1.0
  process_pos_std: 4.2104816e-06
  process_size_std: 1.2950349
  process_vel_std: 0.13281414
  process_size_vel_std: 0.003452712
  process_accel_std: 0.1
  process_size_accel_std: 0.1
  measurement_pos_std: 0.010384851
  measurement_size_std: 0.11314614
~~~

For each seed the ensemble averages the three predicted boxes at every forecast step before calculating error. The reported synthetic score averages the three seed-specific ensemble scores. The real reference and the archived synthetic reference each use one triplet. [Checkpoint selection diagnostics](../../outputs/fred_synthetic_forecasting/ensemble_scaling/checkpoint_selection.json) · [Test aggregation code](../../outputs/fred_synthetic_forecasting/canonical_test/benchmark.py)

### Prepare and train the final cohort

From the ECFM root, set `$py`, `$sim`, `$simPy` and `$out` as in [Reproduce the experiment](#reproduce-the-experiment). Use the archived captures and `initial.pt` files to reproduce the runs against the original data. To rebuild the archive in a fresh output directory, run the 25,000-window box warm start, the V8 and V10 captures and the V8 spatial position fitting above. Build `synthetic_v15_scale_calibrated` with the V13 generation and capture commands plus the two scale calibration flags. Apply the peripheral pass with `--base "$out\synthetic_v15_scale_calibrated" --output "$out\synthetic_v15_peripheral" --seed 176114` and the real training peak audit. Prepare the ResNet18 and compact configs with the architecture settings above, `--synthetic --events --captured-only --train-samples 12000 --val-samples 2400`, and the following dataset and run names. Use `warm_start` with the box checkpoint to create each `initial.pt`.

| Dataset | Run name | `study prepare --backbone` |
|---|---|---|
| `synthetic_v15_peripheral` | `synthetic_v15_peripheral_warm` | `resnet18` |
| `synthetic_v8_windowed` | `synthetic_v8_positions` | `event_stack_moments` before `fit_event_motion --convolutional` |
| `synthetic_v10_calibrated` | `synthetic_v10_events_compact` | `small_cnn` |

Generate and capture the continuation before building each cohort's anchor manifests. The `resnet` training directory holds the final peripheral export. Its `resnet_base` sibling holds the original captures used by that pass.

~~~powershell
& $py -m experiments.fred_synthetic_forecasting.generate --model "$out\windowed_motion.npz" --method replay --simulator $sim --output "$out\ensemble_scaling\stock_replay" --train 7200 --val 1 --first-id 40000 --seed 84433 --dispersion 1 --annotation-noise 1.10 --motion-validation-fraction .19 --quantize-fraction .90 --acceleration-prior fred --airframe-family stock --label-delay-ms 0 --label-delay-std-ms 0 --track-center-smoothing 0 --render-size 1280 720 --render-rate 120

foreach ($member in 'spatial','compact','resnet') {
    & $py -m experiments.fred_synthetic_forecasting.ensemble_scaling scenarios --root $out --member $member
}

$datasets = "$out\ensemble_scaling\datasets"
$common = @('--split','train','--workers','12','--limit','4800','--fred-density','--recovery-us','100','--forecast-windows-only','--contrast-scale','2.1')
& $simPy -u experiments/fred_synthetic_forecasting/capture.py --dataset "$datasets\spatial" @common --density-profile broad --camera-motion-scale .28 --banking --off-response-us 1000 --region-source-rate 1200
& $simPy -u experiments/fred_synthetic_forecasting/capture.py --dataset "$datasets\compact" @common --density-profile calibrated --camera-motion-scale .38 --banking --off-response-us 1000 --region-source-rate 1500 --target-scale-xy .75 .62
& $simPy -u experiments/fred_synthetic_forecasting/capture.py --dataset "$datasets\resnet_base" @common --density-profile calibrated --camera-motion-scale .38 --motion-attitude --off-response-us 180 --region-source-rate 2200 --target-scale-xy .66 .53 --contrast-spread .6 --temporal-noise .08 --on-contrast-scale 1.12 --size-contrast-slope .85
& $py -m experiments.fred_synthetic_forecasting.ensemble_scaling peripheral --root $out --member resnet --budget 36000 --workers 8

foreach ($member in 'spatial','compact','resnet') {
    & $py -m experiments.fred_synthetic_forecasting.ensemble_scaling runs --root $out --member $member --budget 36000
    foreach ($seed in 123,321,725) {
        $config = "$out\ensemble_scaling\runs\${member}_36000_s$seed\config.yaml"
        & $py -m experiments.fred_synthetic_forecasting.train --config $config
        if ($LASTEXITCODE) { throw "Fit failed for $member, seed $seed" }
    }
}
~~~

After the full capture, the `runs` stage can also prepare the two smaller budgets from the nested cohorts. The 24,000-window configurations store a checkpoint every epoch, which makes the matched-update evaluation possible. The local ECFM environment uses Python 3.12.5 and PyTorch 2.6.0 with CUDA 12.4. The sibling UAVSim checkout is `718a1d4` and its environment uses Python 3.14.0 and Panda3D 1.10.16. [Recorded capture driver](../../outputs/fred_synthetic_forecasting/ensemble_scaling/capture_sweep.ps1) · [Recorded training driver](../../outputs/fred_synthetic_forecasting/ensemble_scaling/train_sweep.ps1)

## Canonical test evaluation

Pass `--split test` to `study score` or `study compare` with a configuration that defines `data.split_files.test`. It uses that list and `data.max_samples_test`. The canonical benchmark extends the existing track annotations with the repository's coordinate converter for the test recordings that lack `cleaned_tracks.txt`. It writes the resulting label view and manifests to `outputs/fred_synthetic_forecasting/canonical_test` and reads the RAW streams from the original dataset. The benchmark reports the full test split and both track annotation sources separately.

On this machine the canonical label view and cached stacks are already prepared. The benchmark validates the checkpoint plan and evaluates all 101,937 shared anchors. The 25 existing-track recordings supply 75,975 anchors. Coordinate conversion supplies the other 25,962 across 22 recordings. For recording 187 the preparation script uses event frame timestamps from `Event/Frames`. FDE measures Euclidean center error at step 24 in sensor pixels. ADE averages center errors over all 24 future steps. The headline scores weight anchors equally, and the paired 95% intervals resample complete recordings 4,000 times with seed 433179. [Test preparation script](../../outputs/fred_synthetic_forecasting/canonical_test/prepare.py) · [Test coverage](../../outputs/fred_synthetic_forecasting/canonical_test/test_coverage.json)

~~~powershell
& $py -m outputs.fred_synthetic_forecasting.canonical_test.benchmark --plan-only
& $py -m outputs.fred_synthetic_forecasting.canonical_test.benchmark
~~~

## Play back the final training clips

The playback export reads the exact indexed RAW and cleaned training boxes for the chosen member. The native viewer overlays those boxes at the event cursor and linearly interpolates between label samples. The capture has events only in the forecast-window portion of the 1.4 s clip, around 0.24–0.57 s for V8 and 0.28–0.61 s for V10 and V15. The viewer shows blank event frames outside those spans. Its accumulation setting controls the polarity overlay for inspection. The trained model uses three time bins and the normalization described above.

The initial playback export treated the top-left coordinates in `cleaned_tracks.txt` as box centers. It drew every box half a box width to the left and half a box height up. The corrected export preserves the original box corners and timestamps. All 504 displayed annotations across the 12 examples match their `Event_YOLO` labels. The forecasting loader already converted the top-left coordinates correctly. [Remaining event-to-label alignment](TRAILS.md#alignment-in-the-final-training-cohort)

The four examples span sparse and dense activity, an archived clip, both extensions of the training cohort and different types of motion. All four IDs occur in the 36,000-window training manifests for all three members. Counts below are for one matched 100 ms training window per clip, before crop or normalization. The spatial window ends 40 ms earlier on the rendering clock by design.

| Clip | What to look for | ResNet18 / spatial / compact events |
|---|---|---:|
| `10003` | Archived small racer clip. Sparse target events fall within the box amid very different amounts of background activity. | 1,774 / 11,118 / 40,499 |
| `42400` | Fast lateral replay past buildings. At 8 ms the target is ahead of the box center in the shifted ResNet18 and compact captures. At 100 ms the trail crosses the box and buildings show up elsewhere in the frame. | 40,588 / 61,550 / 164,531 |
| `42415` | Small, low-activity UAV. The V8 and compact clips have 49 and 61 events inside the current box over the inspected 100 ms window. | 843 / 83 / 796 |
| `44818` | Larger target. The two stock captures give visible arm-like patterns at 8 ms. The V15 capture has strong surrounding activity and a dense trail after 100 ms. | 238,548 / 12,713 / 17,769 |

[Matched clip inspection sheet](../../outputs/fred_synthetic_forecasting/ensemble_scaling/playback/training_clips.png)

Run this from the ECFM root. Set `$member` to `resnet`, `spatial` or `compact`, and choose any clip from the table. The `resnet` folder is the one actually used for training, with the peripheral activity pass applied.

~~~powershell
$root = (Resolve-Path 'outputs/fred_synthetic_forecasting/ensemble_scaling').Path
$member = 'resnet'
$clip = '42400'
$view = "$root/playback/$member/$clip"
& .\.venv312\Scripts\python.exe -m experiments.fred_synthetic_forecasting.export_playback "$root/datasets/$member/$clip" --output $view
if ($LASTEXITCODE) { throw 'Playback export failed' }

Push-Location '..\uav_control'
try {
    & .\.venv\Scripts\python.exe examples/visualize_synthetic_dataset.py $view --speed .25 --skip-ms 33.333 --accumulation-ms 8
} finally {
    Pop-Location
}
~~~

Use Space to pause, Left and Right to step by about one label interval, Home to restart, and Q to exit. The default `instant` box display follows the cleaned label track. The export only has event and UAV annotation streams. Use `--accumulation-ms 100` to see the longer trails. Add `--headless --output "$view/trails.mp4"` to save a video with the same playback settings.

## Fixed camera and crop normalization

The follow-up replays the archived scenarios with `--camera-motion-scale 0`. It keeps each camera's sampled starting position, field of view and pitch. The target follows the same camera-relative replay and the renderer uses each member's original airframe, timing, event sensor and density settings. The ResNet18 still gets the peripheral activity pass. There are paired fits with the existing moving-camera captures and the new fixed-camera captures. Both divide the cropped three-bin stack by its joint maximum and use that setting on the real validation inputs. Checkpoint selection uses the same synthetic validation clips under each camera condition. The first comparison uses the archived 12,000-window cohort and seed 123.

From the ECFM root, prepare the matching split and fit configurations, capture with the fixed camera, and save each recording as an event-only native UAVSim sequence.

~~~powershell
$py = '.\.venv312\Scripts\python.exe'
$out = 'outputs\fred_synthetic_forecasting\static_camera_joint_12000'
& $py -m experiments.fred_synthetic_forecasting.static_camera prepare
& $py -m experiments.fred_synthetic_forecasting.static_camera capture --workers 12
& $py -m experiments.fred_synthetic_forecasting.static_camera native --workers 6
~~~

The indexed FRED captures are in `datasets` and the permanent native playback sequences are in `native/<member>/<clip>`. The native files contain the exact training events and annotation clock. They cover the same event interval as the 800 ms forecasting dataset. The general UAVSim FRED capture CLI has a `--native-output-dir` option for its multimodal capture. This follow-up uses the forecasting replay renderer and writes a compatible event-only native sequence from its final event stream, after any peripheral pass. The viewer uses the annotation timestamps for playback when a clip has zero events.

~~~powershell
$view = (Resolve-Path "$out\native\resnet\10003").Path
Push-Location '..\uav_control'
try {
    & .\.venv\Scripts\python.exe examples/visualize_synthetic_dataset.py $view --speed .25 --accumulation-ms 8
} finally {
    Pop-Location
}
~~~

The following commands train the matched controls from their archived warm starts and benchmark the two ensembles on the same held-out real FRED anchors.

~~~powershell
$checkpoints = @()
foreach ($arm in 'moving_joint','static_joint') {
    foreach ($member in 'resnet','spatial','compact') {
        $run = "$out\runs\$($arm)_$($member)_12000_s123"
        & $py -m experiments.fred_synthetic_forecasting.train --config "$run\config.yaml"
        if ($LASTEXITCODE) { throw "Fit failed for $arm $member" }
        $checkpoints += "$run\best.pt"
    }
}
& $py -m experiments.fred_synthetic_forecasting.study compare --config "$out\real_validation_joint.yaml" --checkpoints @checkpoints --ensemble 1 2 3 --ensemble 4 5 6 --pair 1 4 --pair 2 5 --pair 3 6 --pair 7 8 --horizon-curve --zero-event-ablation --output "$out\validation_comparison.json"
~~~

Pass `--budget 36000 --seeds 123 321 725` to prepare the original larger cohort and three fits. Supply the same budget to the capture and native commands. Use `--members` and `--ids` to capture or export a subset.

The 12,000-window ensemble scored 78.85 px with the fixed camera and 79.07 px with the moving camera on the matched real validation anchors. [Fixed-camera results and event ablation](RESULTS.md#fixed-camera-with-crop-normalization)

### Scaling the jointly normalized ensembles

The 24,000- and 36,000-window runs use seed 123 and the same three architectures and warm-start checkpoints as the 12,000-window runs. The real FRED cohorts use increasingly long prefixes of the same seeded training-window permutation. The two synthetic arms share the archived anchor manifests at each budget. The fixed-camera dataset reuses the 2,400 training and 450 validation captures per member from the 12,000-window run, and adds 2,400 distinct clips per member at each larger budget. Both synthetic arms keep their archived synthetic validation clips for checkpoint selection. All comparisons use the same 2,400 real validation anchors. [Run plan](../../outputs/fred_synthetic_forecasting/joint_scaling/plan.json)

The larger configurations, captures and training scripts are under `outputs/fred_synthetic_forecasting/joint_scaling`. The two larger fixed-camera cohorts share a capture directory. The resolved configs retain the separate training anchor manifests, and each clip has a persistent native playback export. The 12,000-window datasets remain available in their original directories.

The completed comparison covers all three training sources at all three window budgets. [Scaling results](RESULTS.md#scaling-with-crop-normalization)
