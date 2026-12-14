# FRED synthetic forecasting results

The common benchmark has 2,400 forecast anchors from 19 usable real FRED folders. The folder split reserved 20% of the canonical training folders before fitting the synthetic motion prior. The real holdout served as the common comparison set throughout development. Each forecast has 12 history boxes and 24 future boxes. Event runs use the default three-channel `event_stack` over the trailing 100 ms.

[Forecast error at all 24 steps](../../outputs/fred_synthetic_forecasting/forecast_error_curves.png) · [Final recipe and playback](README.md#reproduce-the-36000-window-ensemble)

| Matched configuration | FRED-trained FDE (px) | Synthetic-trained FDE (px) |
|---|---:|---:|
| Box history, 12,000 training anchors | 80.89 | 85.42 |
| Compact event residual | 78.06 | 81.24 |
| ResNet18 event residual | 71.23 | 81.26 |
| Three-model event ensemble, best synthetic combination | 71.54 | 77.77 |

These are paired anchor-weighted means. The best synthetic ensemble uses the scale-calibrated peripheral ResNet18, the higher-diversity spatial encoder, and the stock compact model. Its **+6.22 px** gap has a 95% folder-bootstrap interval of **+3.06 to +9.50 px**. Removing events raised its FDE by **3.31 px** with a 95% interval of **+1.71 to +5.06 px**. [Final paired ensemble benchmark](../../outputs/fred_synthetic_forecasting/paired_ensembles_balanced.json)

## How the experiment converged

1. **Establish box-only transfer.** FRED replay matched the median box size and came close on displacement and acceleration. At 12,000 windows the paired real validation FDE was 85.42 px for synthetic training and 80.89 px for FRED training. Independent acceleration proposals raised synthetic FDE to 101.73 px. The winning runs retain the recorded position and velocity dependence, with an independent-proposal switch available for controls. A box warm start also stabilized early event training, reducing the first synthetic ResNet18's FDE from 113.16 to 85.86 px. [Box history](#box-history) · [Initial event capture](#initial-event-capture)
2. **Measure the event signal before choosing a simulator setting.** Same-pixel repeats support an effective recovery period near 100 µs. The median ON/OFF gap near 1 ms required high-rate target imagery and a falling-light response. Hiding the blades removed much of the fast polarity cycling in a matched simulation. The observed UAV trails also shortened when camera-plane translation was compensated or the accumulation window was shortened. Recovery, rotor visibility, sampling rate and OFF response each account for different parts of the event cloud. [Trail and sensor controls](TRAILS.md#matched-simulator-controls)
3. **Match what the training crop sees.** The real event footprint typically occupied 49% of the cleaned box width and 29% of its height. The generator kept FRED-like boxes and shrank the visual target for the calibrated captures. Shifting the labels by 40 ms on identical RAW moved the measured event-center lead much closer to FRED. Geometry sweeps found excessive repeated blade patterns, especially on small synthetic UAVs. Varying body and rotor shape, and softening small blades, yielded no clear forecast gain over the matched fresh control. FRED lacks per-event body and blade assignments, so the repeated-pixel audit measures a signature rather than a body-to-propeller event ratio. [Annotation footprint](TRAILS.md#annotation-footprint-and-alignment) · [Matched geometry study](#matched-airframe-geometry-variation)
4. **Account for full-frame normalization.** FRED had peripheral pixels that often set the full-frame peak. The synthetic crops were missing much of that variation. Adding sparse repeating points outside the target region moved that statistic toward FRED and improved the matched ResNet18. Further burst thinning gave the closest target event-count distribution but increased forecasting error. Count agreement alone was insufficient to select a training capture. [Normalization and density controls](#background-and-stack-normalization)
5. **Keep the three complementary models.** The spatial CNN transferred well after supervised center fitting and the calibrated compact model worked well on its own. The high-rate peripheral ResNet18 made stronger use of the event stack. Equal-weight forecast averaging with each model on its best-performing recipe reached 77.77 px on the real validation split, with a 3.31 px event gain. Early 7,200-window controls showed that adding events could worsen a single model. That result led us to measure both the absolute error and the effect of zeroing events. [Ensemble validation](#higher-diversity-event-captures) · [7,200-window controls](README.md#training-window-overlap)
6. **Scale clip coverage and select checkpoints on validation.** At fixed 7,200 windows, moving from five to two windows per clip improved the event arm by 4.46 px. Going from two to one gave no further clear improvement. The final sweep kept five windows per new clip and grew the number of clips from 2,400 to 7,200. Enlarging the cohort improved the ensemble even with matched optimizer updates at 24,000 windows. Training to the last epoch increased real validation error, while scaling the data and selecting epochs on synthetic validation increased the measured event gain. The frozen 36,000-window ensemble closed about 60% of the original synthetic ensemble's gap to FRED on the canonical test split. [Scaling and early stopping](#scaling-the-event-ensemble) · [Frozen test comparison](#canonical-fred-test-split)

## Box history

| Training source | Training anchors | Center ADE (px) | 800 ms center FDE (px) | Mean IoU |
|---|---:|---:|---:|---:|
| Real FRED | 12,000 | 37.36 | 80.99 | .3049 |
| Synthetic simulated scenarios | 12,000 | 39.36 | 85.54 | .3023 |
| Real FRED, larger training sample | 25,000 | 35.91 | 78.35 | .3113 |
| Synthetic scenarios, larger training sample | 25,000 | 38.73 | 84.75 | .3018 |

The matched 12,000-anchor synthetic run increased FDE by 5.6%. A separate paired calculation weighted every anchor equally and gave a +4.54 px gap with a 95% folder-bootstrap interval of +1.37 to +8.06 px. The standard study metrics average batches, so they differ slightly from the paired calculation. [Real box metrics](../../outputs/fred_synthetic_forecasting/real_boxes/metrics.jsonl), [Synthetic box transfer](../../outputs/fred_synthetic_forecasting/v3_box_transfer.json), [Paired box comparison](../../outputs/fred_synthetic_forecasting/paired_boxes.json), [Larger synthetic box run](../../outputs/fred_synthetic_forecasting/v3_box_extended_transfer.json)

At 25,000 anchors, both checkpoints improved. The paired FDE gap was +6.47 px with a 95% interval of +4.37 to +9.30 px. [Larger matched box runs](../../outputs/fred_synthetic_forecasting/paired_boxes_extended.json)

The synthetic and real training audits both have a median 35 × 28 px anchor box. Median 800 ms displacement is 112.0 px in the synthetic sample and 116.3 px in FRED. Median fitted acceleration magnitude is 200.5 versus 210.5 px/s². The calibrated synthetic labels still have more median frame-to-frame box curvature, at 5.97 versus 4.22 px. [Real training boxes](../../outputs/fred_synthetic_forecasting/audit_real_train_boxes.json), [Synthetic training boxes](../../outputs/fred_synthetic_forecasting/audit_synthetic_v3_train_boxes.json)

A matched clean-track smoothing run reduced median curvature to **4.25 px** and reached **85.60 px** paired FDE, versus **85.42 px** for the original synthetic clean tracks. The generation option keeps the box widths and heights and edits the clean track centers. [Smoothed training box statistics](../../outputs/fred_synthetic_forecasting/audit_synthetic_mid_smooth_boxes.json), [Smoothed box comparison](../../outputs/fred_synthetic_forecasting/paired_mid_smooth_boxes.json)

The independent-acceleration control changes the proposal distribution before checking visibility. This preserves realistic in-frame tracks and leaves a smaller position dependence.

| Fitted acceleration correlation | FRED train | FRED-prior synthesis | Independent proposals |
|---|---:|---:|---:|
| Horizontal position with horizontal acceleration | −.384 | −.415 | −.125 |
| Vertical position with vertical acceleration | −.234 | −.204 | −.085 |
| Horizontal velocity with horizontal acceleration | −.335 | −.340 | −.049 |
| Vertical velocity with vertical acceleration | −.427 | −.450 | +.007 |

[Independent acceleration audit](../../outputs/fred_synthetic_forecasting/audit_independent_train_boxes.json)

On the real validation anchors, the paired 12,000-anchor box runs scored **85.42 px FDE** with the FRED prior and **101.73 px** with independent acceleration proposals. [Paired independent-acceleration control](../../outputs/fred_synthetic_forecasting/paired_boxes_independent.json)

## Initial event capture

| Training source and model | Training anchors | Center ADE (px) | 800 ms center FDE (px) | Mean IoU |
|---|---:|---:|---:|---:|
| Real FRED, ResNet18 | 12,000 | 33.03 | 72.65 | .3333 |
| Initial synthetic capture, ResNet18 | 12,000 | 49.00 | 113.16 | .2781 |
| Real FRED, ResNet18 warm-started with real boxes | 12,000 | 32.29 | 71.45 | .3269 |
| Initial synthetic capture, ResNet18 warm-started with synthetic boxes | 12,000 | 39.35 | 85.86 | .3012 |
| Real FRED, compact CNN warm start | 12,000 | 35.07 | 78.07 | .3202 |
| Fitted and retimed synthetic region pilot, compact CNN warm start | 3,300 | 38.69 | 84.57 | .3000 |

The compact pilot mainly retained its box model's accuracy. Zeroing its real validation event input changed paired FDE from 84.64 to 84.72 px. The corresponding real-trained compact model gained 4.18 px from the input. [Initial synthetic event comparison](../../outputs/fred_synthetic_forecasting/paired_v3_warm_events.json), [Fitted-region compact pilot](../../outputs/fred_synthetic_forecasting/paired_v7_pilot_compact.json)

## Higher-diversity event captures

The first high-diversity export has 2,400 training and 450 validation scenes. A conventional ResNet18 trained on 12,000 synthetic anchors reached **95.08 px FDE** on the real validation split. Using the simulator's visible motion to pretrain the event encoder improved transfer. The fixed moments encoder reached **83.00 px FDE**, and a learned spatial encoder reached **80.52 px FDE**, both from 12,000 forecast anchors. [Standard event run](../../outputs/fred_synthetic_forecasting/v8_events_cold_transfer.json), [Moments encoder run](../../outputs/fred_synthetic_forecasting/v8_full_physical_transfer.json), [Spatial encoder run](../../outputs/fred_synthetic_forecasting/v8_positions_transfer.json)

The paired comparison of the same spatial encoder trained on each source gave **78.07 px FDE** for real training and **80.56 px** for synthetic training. The **+2.48 px** gap had a 95% folder-bootstrap interval of **−0.08 to +5.44 px**. The spatial encoder's paired event gain was **0.66 px** for real training and **0.35 px** for synthetic training, with both intervals spanning zero. The same high-diversity synthetic data gave a **0.76 px** event gain for the different moments encoder (95% interval **+0.25 to +1.34 px**). The lower error of the spatial run includes the effect of training the complete residual model with that encoder. [Matched spatial encoders](../../outputs/fred_synthetic_forecasting/paired_positions_v8.json), [Paired moments encoder results](../../outputs/fred_synthetic_forecasting/paired_v8_full_events.json)

| Calibrated stock-airframe event model | Center ADE (px) | 800 ms center FDE (px) |
|---|---:|---:|
| ResNet18, cold start | 41.15 | 90.29 |
| ResNet18, box warm start | 36.99 | 82.78 |
| Compact CNN, box warm start | 36.68 | 81.14 |
| Learned spatial encoder, box warm start | 37.66 | 83.79 |

The calibrated stock-airframe compact model's paired FDE was **81.24 px** versus **78.06 px** for real training. Zeroing its event input cost **1.02 px** with a 95% interval of **−1.29 to +3.51 px**. Its improvement was concentrated in larger and faster targets on this split. The real-trained compact model gained **5.94 px** on boxes 21–56 px wide. The synthetic compact model gained **0.16 px** in that same group and **2.62 px** beyond 56 px. [Paired compact runs](../../outputs/fred_synthetic_forecasting/paired_v10_compact.json), [Event gains by size and speed](../../outputs/fred_synthetic_forecasting/event_gain_subgroups.json)

The calibrated synthetic ResNet18 used the event stream more strongly. Zeroing it increased paired FDE from **82.81 to 92.55 px**, a **9.74 px** increase with a 95% interval of **+4.94 to +16.21 px**. Preserving each pixel's total activity while reversing the three bins increased FDE by **23.33 px**. Keeping the target vicinity alone cost **0.43 px**. The box-only control that continued training on the same labels reached **82.22 px FDE**, and the matching real ResNet18 warm start reached **71.35 px**. The smaller synthetic model showed the stronger absolute result in this capture. [Paired ResNet18 runs](../../outputs/fred_synthetic_forecasting/paired_v10_resnet.json), [Synthetic ResNet18 event interventions](../../outputs/fred_synthetic_forecasting/event_content_v10_on_real.json), [Same-label box control](../../outputs/fred_synthetic_forecasting/v10_boxes_warm_transfer.json), [Matched real warm start](../../outputs/fred_synthetic_forecasting/real_events_warm_matched_transfer.json)

Averaging the calibrated stock-airframe ResNet18 forecast and the first high-diversity spatial-encoder forecast gave **78.54 px** FDE. Averaging the corresponding real-trained architectures gave **71.01 px**. The paired gap was **7.54 px** with a 95% interval of **+4.77 to +11.11 px**. Zeroing the inputs of both members raised FDE by **4.28 px** for synthetic training and **6.46 px** for real training. The forecasts use equal weights. [Matched two-model ensembles](../../outputs/fred_synthetic_forecasting/paired_ensembles_v10_v8.json)

Adding the matched compact CNN gives **78.19 px** with synthetic training and **71.54 px** with real training. Removing all three members' event inputs costs **3.47 px** for synthetic training with a 95% interval of **+1.06 to +6.30 px**. The real ensemble loses **6.72 px**. [Matched three-model ensembles](../../outputs/fred_synthetic_forecasting/paired_ensembles_three.json)

Replacing the stock airframes with the five procedural proxies at the same camera settings reduced paired ResNet18 FDE from **82.81 to 81.78 px**. The replacement's 95% interval was **−4.88 to +2.27 px**. Both used the same target paths, labels, sensor settings, and box initialization. The proxy ResNet18 gained **8.74 px** from events on the common real validation anchors. Averaging it with the synthetic spatial and compact models yielded **77.99 px**. [Paired airframe training control](../../outputs/fred_synthetic_forecasting/paired_airframe_models.json), [Ensembles with the procedural airframes](../../outputs/fred_synthetic_forecasting/paired_ensembles_airframes.json)

The pilot capture audits used 300 windows from synthetic validation and 400 from training FRED. The numbers below are 10th, median and 90th percentiles for one causal 100 ms window.

| Capture | Full sensor event counts | Anchor crop event counts | Event-stack occupancy |
|---|---:|---:|---:|
| Real FRED, training | 1,890 / 9,125 / 99,391 | 156 / 1,028 / 11,654 | .0035 / .0170 / .1029 |
| Calibrated stock | 177 / 6,633 / 74,967 | 128 / 850 / 3,342 | .0020 / .0104 / .0656 |
| Matched procedural airframes | 416 / 7,086 / 76,258 | 174 / 1,140 / 4,005 | .0028 / .0130 / .0679 |
| Fast response, variable contrast and rotor rate | 1,181 / 10,384 / 88,160 | 152 / 1,709 / 11,822 | .003 / .015 / .082 |
| Tighter visual extent and variable annotation clock | 759 / 6,341 / 58,323 | 80 / 1,173 / 6,655 | .0033 / .0139 / .0524 |

[Real event audit](../../outputs/fred_synthetic_forecasting/audit_real_train_events.json), [Calibrated stock audit](../../outputs/fred_synthetic_forecasting/audit_synthetic_v10_val_events.json), [Matched procedural airframe audit](../../outputs/fred_synthetic_forecasting/audit_synthetic_v11_val_events.json), [Fast-response audit](../../outputs/fred_synthetic_forecasting/audit_synthetic_v13_val_events.json), [Tighter-footprint audit](../../outputs/fred_synthetic_forecasting/audit_synthetic_v14_val_events.json)

The completed fast-response proxy training set matched the FRED same-pixel polarity timing closely, at **1.051 ms** versus **1.006 ms** for the median opposite-polarity gap. Its median event-center lead was **23.77 ms** versus **23.48 ms**. Its median crop count was **3,119** versus **1,028** in FRED, so the complete training set had stronger target activity than the early synthetic validation pilot. [Full fast-response training statistics](../../outputs/fred_synthetic_forecasting/audit_synthetic_v13_full_train.json), [Full fast-response trail measurements](../../outputs/fred_synthetic_forecasting/trails_synthetic_v13_full_train.json)

The fast-response ResNet18 reached **81.26 px** paired FDE. Its box-only control continued training on the same annotation tracks and reached **82.29 px**. Averaging three architectures trained on the fast-response dataset gave **78.98 px**, with a **4.50 px** event-input gain. Combining the fast-response ResNet18, high-diversity spatial encoder and calibrated stock compact model gave **77.85 px** versus **71.54 px** for the corresponding real-trained ensemble. Its **3.43 px** event gain had a 95% interval of **+1.40 to +6.08 px**. [Identical track checks](../../outputs/fred_synthetic_forecasting/matched_labels.json), [Fast-response model comparisons](../../outputs/fred_synthetic_forecasting/paired_ensembles_v13.json)

Calibrating contrast by apparent size moved the training crop median to **2,417 events**, the stack occupancy median to **.019** versus **.017** in FRED, and the same-pixel median to **1.148 ms**. Its original ResNet18 scored **84.67 px** FDE on the real validation split. [Scale-calibrated training audit](../../outputs/fred_synthetic_forecasting/audit_synthetic_v15_full_train.json), [Scale-calibrated timing audit](../../outputs/fred_synthetic_forecasting/trails_synthetic_v15_full_train.json), [Scale-calibrated model](../../outputs/fred_synthetic_forecasting/v15_events_warm_transfer.json)

The [trail and annotation audit](TRAILS.md) reports the source-rate, recovery, OFF-response, geometry, and label-clock measurements used to build the follow-up event captures.

## What contributes to the event gain

The paired intervention scores use the same 2,400 real anchors. Zeroing the event input increased FDE by **8.60 px** for the real-trained warm ResNet18 (95% folder-bootstrap interval **+5.05 to +12.89 px**) and by **4.18 px** for the real-trained compact model. The first synthetic physical-motion model gained **0.41 px** (95% interval **+0.04 to +0.82 px**).

| Intervention on the real-trained warm ResNet18 | Change in 800 ms FDE |
|---|---:|
| Keep activity near the last four boxes | +1.43 px |
| Keep surrounding activity | +8.99 px |
| Replace the three time bins with their mean | +21.13 px |
| Reverse the three time bins | +33.63 px |

The spatial region is a padded rectangle swept over the last four history boxes. The two time interventions preserve each pixel's total activity and test sensitivity to temporal order. These are inference-time interventions and can change the model's input distribution. The experiment establishes that the real-trained checkpoint uses time-ordered activity near the UAV. [Real event interventions and paired intervals](../../outputs/fred_synthetic_forecasting/event_content_interventions.json)

The reverse transfer also exposed a timing gap. The real-trained ResNet18 gained 8.60 px on real scenes, but gained **−21.90 px** on the unretimed high-diversity synthetic validation set. The calibrated stock-airframe pilot with an adjusted annotation clock reduced that loss to **3.80 px**. Several capture parameters changed together, and the same-RAW clock sweep isolates the annotation-clock effect. [Unretimed synthetic interventions](../../outputs/fred_synthetic_forecasting/event_content_v8.json), [Calibrated stock-airframe interventions](../../outputs/fred_synthetic_forecasting/event_content_v10.json)

In the continuous-capture clock control, the same 900 synthetic anchors and RAW files gave a **26.24 px** event-input penalty with the original clock and **11.36 px** after a 40 ms annotation shift. An 80 ms shift reduced the penalty to **4.70 px**. The calibrated datasets use 40 ms because it brought their observed event-center lead close to the training FRED measurement. [Unshifted clock](../../outputs/fred_synthetic_forecasting/clock_v7_0.json), [40 ms shift](../../outputs/fred_synthetic_forecasting/clock_v7_40.json), [80 ms shift](../../outputs/fred_synthetic_forecasting/clock_v7_80.json)

## Background and stack normalization

The default stack divides every temporal bin by the highest per-pixel count across the full sensor before cropping. The median peak outside the crop was **14 events per bin** in real FRED and **1–2** in the synthetic captures. The 10th percentile of the crop-to-full peak ratio was **0.136** in FRED and **1.0** in the fast-response simulations. In the real training audit, 55% of stronger peripheral peak pixels had at least half the activity in the preceding 100 ms, and 29% had zero activity there. The peripheral model adds sparse, repeating point sources with calibrated rates. It represents the normalization effect in this experiment without assigning a source to each real peak. [Real peak audit](../../outputs/fred_synthetic_forecasting/audit_real_sensor_peaks.json), [Synthetic peak audit](../../outputs/fred_synthetic_forecasting/audit_v15_sensor_peaks.json), [Peak persistence audit](../../outputs/fred_synthetic_forecasting/peripheral_peak_persistence_real.json)

With that model enabled on the scale-calibrated pilot, the median outside peak rose from **2 to 13 events** and the 10th percentile of the crop-to-full ratio fell from **1.0 to 0.168**. The crop peak distribution was unchanged. On the same synthetic windows, the real-trained compact model gained **3.16 px** from events with peripheral activity and **0.96 px** with the original capture. [Peripheral raw audit](../../outputs/fred_synthetic_forecasting/audit_v15_peripheral_sensor_peaks.json), [Original capture intervention](../../outputs/fred_synthetic_forecasting/event_content_v15.json), [Peripheral capture intervention](../../outputs/fred_synthetic_forecasting/event_content_v15_peripheral.json)

In the matched stock-airframe training control, adding peripheral activity shifted paired transfer FDE from **82.81 to 83.95 px**. The difference's 95% interval was **−0.99 to +3.26 px**. The change improved the normalized sensor statistics, while the original stock model had the stronger forecast score. The original source event records were identical in all 80 spot-checked recordings, with all 480 checked target windows free of added events. [Matched peripheral training control](../../outputs/fred_synthetic_forecasting/paired_peripheral_models.json), [Raw-event integrity checks](../../outputs/fred_synthetic_forecasting/peripheral_integrity.json)

For the scale-calibrated data, adding peripheral activity changed the paired-normalization crop peak median from **.521 to .424**. Real FRED measured **.429**. The real-world transfer FDE changed from **84.67 to 82.30 px** for the ResNet18. [Scale-calibrated peripheral training statistics](../../outputs/fred_synthetic_forecasting/audit_synthetic_v15_peripheral_full_train.json), [Scale-calibrated peripheral model](../../outputs/fred_synthetic_forecasting/v15_peripheral_warm_transfer.json)

The burst-thinned dataset brought its training crop-count percentiles to **149 / 1,116 / 11,572** versus **156 / 1,028 / 11,654** in FRED. The same-pixel opposite-polarity median was **1.035 ms** and the median event-center lead was **24.33 ms**. Its median stack occupancy was **.015** versus **.017** in FRED, and its median stack peak was **.309** versus **.429**. This capture had the closest crop-count distribution in the tested training samples. The polarity balance and spatial activity retained measurable differences. [Calibrated density training audit](../../outputs/fred_synthetic_forecasting/audit_synthetic_v15_balanced_full_train.json), [Calibrated density trail audit](../../outputs/fred_synthetic_forecasting/trails_synthetic_v15_balanced_full_train.json)

The paired ResNet18 FDE was **84.77 px** for the scale-calibrated capture, **82.40 px** with peripheral activity, and **85.56 px** after burst thinning. The density-calibrated compact model reached **89.33 px**, compared with **81.24 px** for the calibrated stock compact model. The closer raw event-count statistics came with a higher forecast error for these density-calibrated models. [Matched density and peripheral models](../../outputs/fred_synthetic_forecasting/paired_v15_density_models.json), [Compact density control](../../outputs/fred_synthetic_forecasting/v15_balanced_compact_transfer.json)

## Matched airframe geometry variation

Each arm uses the same 3,600 replay clips and 7,200 forecast windows. The annotations, sensor settings, ResNet18 warm start and 2,400 real validation anchors are shared. Each number averages three fits. The fresh control rerenders the original V13 geometry. Differences and 95% recording-bootstrap intervals use that control as the reference.

| Geometry | 800 ms real FRED center error | Difference from fresh control |
|---|---:|---:|
| Fresh V13 control | 81.17 px | — |
| Body variation | 80.96 px | −0.21 px [−1.03, +0.52] |
| Propeller variation | 81.05 px | −0.12 px [−0.52, +0.35] |
| Body and propeller variation | 81.94 px | +0.78 px [−0.82, +2.57] |
| Body and propeller variation with softer blades | 80.84 px | −0.33 px [−1.53, +0.99] |

Softer blades improved the combined-geometry point estimate by 1.11 px, with a paired interval of −2.45 to +0.07 px for soft minus opaque blades. The earlier saved V13 capture scored 80.52 px. The matched 7,200-window boxes-only model scored 80.02 px. The real-trained ResNet18 reference used 12,000 windows and scored 71.23 px. [Paired geometry scores](../../outputs/fred_synthetic_forecasting/geometry_study/score_summary.json) · [Blade-visibility comparison](../../outputs/fred_synthetic_forecasting/geometry_study/blade_visibility_comparison.json)

In 521 size- and speed-matched audit windows per source, the fraction with at least three pixels showing repeated cycles was 64.5% for the fresh control, 59.9% for combined geometry, 60.5% for softer blades, and 32.6% for real FRED. For targets under 21 px, the fractions were 53%, 45%, 42% and 13%, respectively. Median detected periods stayed around 3.6 ms in synthetic windows and 1.7 ms in FRED. [Matched RAW audit](../../outputs/fred_synthetic_forecasting/geometry_study/full_audit.json) · [All-capture settings and integrity](../../outputs/fred_synthetic_forecasting/geometry_study/capture_integrity.json)

## Scaling the event ensemble

The ensemble averages predicted boxes from the scale-calibrated peripheral ResNet18, V8 spatial encoder, and calibrated stock compact CNN. Each budget uses three independent training seeds, the original warm starts and the same synthetic validation split for checkpoint selection. The spatial encoder stays frozen. Evaluation uses the same 2,400 real FRED anchors from 19 recordings and the trailing 100 ms `event_stack`. Paired intervals resample those recordings and average the three fits.

| Windows per member | Synthetic replay clips | ResNet18 FDE (px) | Spatial FDE (px) | Compact FDE (px) | Ensemble FDE (px) | Ensemble error increase with events zeroed (px) |
|---:|---:|---:|---:|---:|---:|---:|
| 12,000 | 2,400 | 81.81 | 82.85 | 82.45 | 78.75 | +2.61 |
| 24,000 | 4,800 | 79.79 | 83.19 | 81.02 | 76.93 | +4.05 |
| 36,000 | 7,200 | 77.47 | 83.64 | 79.66 | 75.37 | +5.47 |

The 800 ms ensemble error drops 1.81 px from 12,000 to 24,000 windows, with a paired 95% interval of 0.87 to 2.79 px of improvement. The increase to 36,000 windows improves it by another 1.56 px (0.74 to 2.36 px). The 36,000-window result is 2.39 px below the archived synthetic ensemble's 77.77 px, with a paired interval of −4.72 to +0.67 px for the difference. The real-trained ensemble scored 71.54 px, leaving a gap of 3.83 px (0.89 to 7.12 px). [Learning curve](../../outputs/fred_synthetic_forecasting/ensemble_scaling/ensemble_scaling.png) · [Paired scores](../../outputs/fred_synthetic_forecasting/ensemble_scaling/real_comparison_summary.json)

With the checkpoint search capped at roughly the same number of optimizer updates as the 12,000-window runs, the 24,000-window ensemble scored 76.76 px. It improved by 1.99 px (1.06 to 2.92 px). Using the final epochs increased ensemble FDE over validation-selected checkpoints by 1.88 px at 24,000 windows (0.78 to 3.02 px) and 1.35 px at 36,000 windows (0.47 to 2.11 px). The final epochs had lower synthetic training error and higher synthetic validation error. Event ablation shows an increasing ensemble benefit across the three budgets. At 36,000 windows it increases standalone ResNet18 FDE by 11.61 px and compact CNN FDE by 7.35 px, while reducing the standalone spatial encoder's FDE by 1.48 px. [Checkpoint selection diagnostics](../../outputs/fred_synthetic_forecasting/ensemble_scaling/checkpoint_selection.json) · [Complete comparison and horizon curves](../../outputs/fred_synthetic_forecasting/ensemble_scaling/real_comparison.json)

Each larger budget adds five windows per new clip and retains every original 12,000-window anchor. The same 4,800 new trajectories are rendered under each member's capture settings. They expand coverage from 844 source FRED tracks at 12,000 windows to 1,098 at 24,000 and 1,225 at 36,000, all drawn from the 72 original donor recordings. The median whole-recording RAW event count in the new 36,000-window cohort is 1–9% below the archived cohort across the three capture settings. [Replay coverage](../../outputs/fred_synthetic_forecasting/ensemble_scaling/donor_coverage.json) · [Capture and anchor integrity](../../outputs/fred_synthetic_forecasting/ensemble_scaling/verified_36000.json)

## Canonical FRED test split

The frozen models share 101,937 test anchors from all 47 canonical test recordings. Each forecast has 24 steps at 33.3 ms and the event input is the trailing 100 ms `event_stack`. The 25 recordings with existing cleaned tracks supply 75,975 anchors. The other 22 supply 25,962 anchors using the repository's coordinate-to-track conversion. Recording 187 uses timestamps from its exported event frames. Model selection uses the earlier validation results. The 24,000- and 36,000-window results average three training seeds. [Test coverage](../../outputs/fred_synthetic_forecasting/canonical_test/test_coverage.json) · [Checkpoint plan](../../outputs/fred_synthetic_forecasting/canonical_test/checkpoint_plan.json)

The matched architectures use different event-window budgets in the headline comparison, 36,000 per synthetic member and 12,000 per real member. The archived 12,000-window synthetic triplet gives the equal-budget comparison. [Warm starts and training settings](README.md#forecast-model-and-ensemble)

| Model | FRED 12,000 FDE (px) | Archived synthetic 12,000 FDE (px) | Synthetic 24,000 matched updates FDE (px) | Synthetic 36,000 FDE (px) |
|---|---:|---:|---:|---:|
| Three-model ensemble | 65.17 | 71.30 | 68.85 | 67.63 |
| ResNet18 | 66.25 | 76.40 | 73.38 | 71.47 |
| Spatial encoder | 70.13 | 73.94 | 73.84 | 74.42 |
| Compact CNN | 70.00 | 74.53 | 72.86 | 73.22 |

The 36,000-window ensemble improves on the archived synthetic ensemble by 3.66 px at 800 ms, with a paired 95% recording-bootstrap interval of 2.60 to 4.82 px of improvement. Its gain over the 24,000-window matched-update variant is 1.22 px (0.77 to 1.69 px). Compared with the real-trained ensemble, the gap is 2.47 px on the full test split (1.50 to 3.41 px), 2.98 px on recordings with existing tracks (1.84 to 4.13 px), and 0.96 px on recordings with tracks built from coordinates (−0.53 to 2.26 px). Full-split ensemble ADE is 30.85 px for the real-trained model and 31.80 px for the 36,000-window synthetic model. [Test forecast curves and paired gaps](../../outputs/fred_synthetic_forecasting/canonical_test/test_comparison.png) · [Test scores by annotation source](../../outputs/fred_synthetic_forecasting/canonical_test/test_scores.json)

Zeroing events increases FDE by 5.90 px for the 36,000-window synthetic ensemble (4.28 to 7.66 px) and 4.40 px for the real-trained ensemble (3.66 to 5.12 px). The strongest standalone synthetic checkpoint family is the 36,000-window ResNet18, which the synthetic ensemble improves on by 3.84 px (2.70 to 5.11 px). The separate boxes-only references score 71.14 px for 7,200 synthetic windows, 72.32 px for 12,000 real windows, and 70.09 px for 25,000 real windows. [Full paired output](../../outputs/fred_synthetic_forecasting/canonical_test/paired_test.json)

## Fixed camera with crop normalization

The moving and fixed cameras used the same archived 12,000 training windows per member, split and warm starts, with seed 123. Both used the trailing 100 ms `event_stack` with `event_count_normalization: joint_max` during training and evaluation. Each model selected its checkpoint on the 2,400 synthetic validation anchors from its camera condition. The comparison uses 2,400 real validation anchors from 19 recordings and measures center error at 800 ms. The archived moving-camera ensemble with full-frame normalization scored 78.57 px at the same budget and seed. [Reproduction and playback](README.md#fixed-camera-and-crop-normalization) · [Archived ensemble scores](../../outputs/fred_synthetic_forecasting/ensemble_scaling/real_comparison.json)

| Model | Moving camera FDE (px) | Fixed camera FDE (px) | Fixed minus moving, paired 95% interval (px) |
|---|---:|---:|---:|
| ResNet18 | 81.42 | 82.04 | +0.61 [−3.48, +3.80] |
| Spatial | 81.70 | 81.91 | +0.22 [−0.04, +0.48] |
| Compact CNN | 81.49 | 82.53 | +1.04 [+0.15, +1.97] |
| Three-model ensemble | 79.07 | 78.85 | −0.22 [−1.91, +1.08] |

Zeroing events raised ensemble FDE by 1.39 px [0.35, 2.37] with the moving camera and by 2.77 px [1.27, 4.63] with the fixed camera. The largest change was the standalone ResNet18, for which zeroing events raised FDE by 1.77 px [0.29, 3.17] and 11.00 px [6.92, 16.01], respectively. The fixed-camera ensemble gave similar absolute accuracy on this split. These intervals resample real recordings for one fit per arm. [Paired scores and event ablations](../../outputs/fred_synthetic_forecasting/static_camera_joint_12000/validation_comparison.json)

The median full-recording event count on the synthetic training split fell from 34,797 to 14,112 for ResNet18, from 14,228 to 2,325 for spatial, and from 28,290 to 3,838 for compact. The ResNet18 still received the peripheral activity pass. In a check of 19 training windows, the largest difference it made to the jointly normalized crop was \(5.96 \times 10^{-8}\). The native playback export retained all 8,550 captures, including the spatial validation clip with zero events. [Capture and playback verification](../../outputs/fred_synthetic_forecasting/static_camera_joint_12000/capture_verification.json) · [Crop normalization check](../../outputs/fred_synthetic_forecasting/static_camera_joint_12000/smoke_check.json)

### Real FRED training with crop normalization

The three real models used the archived FRED train and validation split, 12,000 training windows per member, seed 123, and their original warm starts. All three used `joint_max` on the cropped 100 ms `event_stack` during training and validation. The spatial encoder kept its original frozen weights. The real validation split selected epochs 11, 7 and 12 for ResNet18, spatial and compact respectively, counting from one. The synthetic checkpoints use their respective synthetic validation splits for selection. [Run configurations and warm starts](../../outputs/fred_synthetic_forecasting/real_fred_joint_12000/settings.json)

| Model | Real FRED FDE (px) | Moving synthetic FDE (px) | Fixed synthetic FDE (px) |
|---|---:|---:|---:|
| ResNet18 | 71.15 | 81.42 | 82.04 |
| Spatial | 78.10 | 81.70 | 81.91 |
| Compact CNN | 74.47 | 81.49 | 82.53 |
| Three-model ensemble | 68.81 | 79.07 | 78.85 |

On the shared 2,400 real validation anchors, the fixed-camera ensemble was 10.04 px behind the real-trained ensemble at 800 ms, with a paired 95% recording-bootstrap interval of 6.29 to 14.76 px. The moving-camera gap was 10.26 px [6.21, 15.09]. Zeroing events increased FDE by 8.91 px [6.06, 12.03] for real training, 1.39 px for moving synthetic training and 2.77 px for fixed synthetic training. The archived full-frame-normalized real ensemble scored 71.54 px on the same validation split. [Paired scores and event ablations](../../outputs/fred_synthetic_forecasting/real_fred_joint_12000/validation_comparison.json)

### Scaling with crop normalization

The larger comparison uses nested 12,000-, 24,000- and 36,000-window training cohorts with seed 123. All models use the same trailing 100 ms `event_stack` and `joint_max` during training and evaluation. The real cohorts cover 1,774, 1,989 and 2,078 tracks from the same 89 recordings. For each synthetic budget, the moving and fixed cameras share the same trajectories and forecast anchors. The comparison uses the validation-selected checkpoints on 2,400 real FRED anchors from 19 recordings. [Cohort verification](../../outputs/fred_synthetic_forecasting/joint_scaling/real_cohort_verification.json) · [Checkpoint selection](../../outputs/fred_synthetic_forecasting/joint_scaling/training_verification.json)

| Windows per member | Real FRED FDE (px) | Moving synthetic FDE (px) | Fixed synthetic FDE (px) |
|---:|---:|---:|---:|
| 12,000 | 68.81 | 79.07 | 78.85 |
| 24,000 | 67.84 | 75.77 | 78.51 |
| 36,000 | 65.27 | 75.03 | 77.10 |

From 12,000 to 36,000 windows, the real ensemble improves by 3.54 px [2.42, 4.43], the moving synthetic ensemble by 4.04 px [2.52, 5.76], and the fixed synthetic ensemble by 1.75 px [−1.22, 4.98]. From 24,000 to 36,000 windows, the differences are 2.57 px [1.43, 3.86], 0.74 px [−0.14, 1.60], and 1.40 px [−0.96, 4.01] in the same order. Intervals are paired 95% recording-bootstrap intervals for one fit per arm and budget. [Paired scaling summary](../../outputs/fred_synthetic_forecasting/joint_scaling/validation_through_36000_summary.json)

At 36,000 windows, the moving-camera ensemble trails real training by 9.76 px [6.44, 13.52] and the fixed-camera ensemble by 11.83 px [8.33, 15.49]. The gap between the two synthetic camera conditions is 2.07 px [−0.27, 4.28]. Zeroing events increases FDE by 11.29 px for real training, 13.00 px for moving synthetic training and 15.55 px for fixed synthetic training. [Full scores and event ablations](../../outputs/fred_synthetic_forecasting/joint_scaling/validation_through_36000.json)

The fixed-camera export contains 22,950 native sequences across the three capture recipes. This includes 14,400 new captures and 8,550 reused captures. [Capture and playback verification](../../outputs/fred_synthetic_forecasting/joint_scaling/capture_verification.json) · [Example from the added clips](../../outputs/fred_synthetic_forecasting/joint_scaling/native/resnet/42400/trails.mp4)
