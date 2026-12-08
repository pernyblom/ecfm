# FRED UAV and propeller trails

The raw timing and the trail shape support different adjustments. Use **100 µs pixel recovery** as a simulator starting point. For rotor timing, render at **3 kHz** in the diagnostic and model a slower response to falling luminance with a **1 ms reference time constant**. This is an empirical approximation for these scenes. The capture code exposes all three settings.

## What the raw data show

The audit used 360 causal 100 ms windows from 88 FRED training folders. The RAW headers identify the Sony IMX636, which is also the sensor reported for FRED's Prophesee EVK4. The sampled headers contain the sensor and stream format but do not give the applied dead-time bias or event filters. [FRED paper](https://arxiv.org/html/2506.05163v1#S3.SSx1)

- The 0.1st percentile of positive same-pixel gaps was **94 µs** for consecutive ON events and **99 µs** for opposite polarities. The median opposite-polarity gap was **1.006 ms**.
- Almost all gaps below 20 µs occurred between two OFF events. There were 25,889 same-OFF pairs at most 2 µs apart, and folders 48 and 50 accounted for 68% of them. These repeats support separate handling of the OFF bursts when estimating a practical recovery setting.
- The median along-track span between the fifth and 95th event-position percentiles was **40.2 px** in the 100 ms window. Compensating for annotated UAV translation reduced it to **25.4 px**. At 10 ms it was **23.9 px** without compensation. Temporal accumulation therefore explains part of the visible UAV trail.

## Matched simulator controls

The sweep uses four moving scenes and four overlapping anchors per scene. It feeds identical rendered frames to different pixel models within each source-rate condition. The propeller control hides blades after setting the same target scale, leaving the camera and target path in place.

| Source and sensor settings | Median opposite-polarity gap |
|---|---:|
| Real FRED | 1.006 ms |
| 120 Hz, 100 µs recovery | 5.844 ms |
| 3 kHz, 50 µs recovery | 0.529 ms |
| 3 kHz, 50 µs recovery, blades hidden | 5.604 ms |
| 3 kHz, 100 µs recovery, 0.5 ms falling response | 0.676 ms |
| **3 kHz, 100 µs recovery, 1 ms falling response** | **0.958 ms** |
| 3 kHz, 100 µs recovery, 1.5 ms falling response | 1.275 ms |

With the 1 ms falling response, changing the recovery setting from 75 to 150 µs moved the median gap from 0.955 to 0.975 ms. It moved the lower cutoff more than the median. Hiding the blades at 3 kHz removed most of the short opposite-polarity activity. FRED labels whole UAVs, so this control isolates blade activity in the simulator. Published work also reports localized event periodicity in FRED UAV boxes. [FRED RPM study](https://arxiv.org/html/2603.01997v1#S3.SS1)

The timing match leaves a spatial gap. In the four matched simulator scenes, fitting the mesh scale to the limiting axis of the visual box reduced the median motion-compensated span from **92.2 px to 57.4 px**. The median fraction of OFF events behind the moving box dropped from **10.3% to 1.5%**, close to the training audit's **1.6%**. The median opposite-polarity gap stayed close to 1 ms. The sweep favors visible, larger UAVs, so its absolute spans and event counts describe those scenes. Lens blur, the target silhouette, propeller geometry and material, and the 8-bit source frames can all affect those clouds.

## Airframe and sensor controls

Five stock UAVSim airframes were each rendered on the same four paths, with the same yaw, background, camera motion, projected scale policy and 100 µs recovery. The table pairs all 16 anchors in each configuration. It includes a comparison at 3 kHz with the 1 ms falling response; the target has the same contracted extent used for the loose-box experiment.

| Stock airframe | Opposite-polarity median at 120 Hz, no falling response (ms) | At 3 kHz, no falling response (ms) | At 3 kHz, 1 ms falling response (ms) | Target events per 100 ms at 3 kHz, 1 ms falling response |
|---|---:|---:|---:|---:|
| Compact | 5.547 | 1.103 | 3.164 | 7,200 |
| Quad X | 4.769 | 1.625 | 2.992 | 7,276 |
| Quad plus | 4.355 | 1.159 | 2.612 | 7,200 |
| Heavy lift | 4.368 | 1.891 | 2.567 | 7,141 |
| Five-inch racer | 4.045 | .305 | 1.112 | 14,634 |

Both changes materially affect the event signal. Raising the source rate shortened the median interval for all five models. With the high-rate sensor configuration fixed, the five-inch racer produced roughly twice as many target events as the other stock models, and its median interval was closest to FRED's 1.006 ms. Swapping the model changes silhouette, propeller geometry, rotor speed and materials together. These measurements establish the sensitivity of the event signal to the airframe. A forecasting comparison with the same paths and labels is needed to measure its effect on transfer. [Matched airframe and sensor data](../../outputs/fred_synthetic_forecasting/trails_airframe_sweep.json)

The five FRED-inspired proxies needed a faster falling-response parameter with these paths. At 3 kHz, their medians ranged from **2.99 to 4.50 ms** with the 1 ms model and **1.26 to 2.17 ms** with a .25 ms model. A .55 px Gaussian applied after rasterization generally made the gap longer. Rendering with twice the spatial resolution and integrating irradiance before simulating pixel events also changed the rotor signal. These tests show that the useful response setting depends on source geometry and sampling. [Airframe timing figure](../../outputs/fred_synthetic_forecasting/airframe_timing_comparison.png), [Proxy response and blur sweep](../../outputs/fred_synthetic_forecasting/trails_proxy_sensor_sweep.json), [Spatial sampling comparison](../../outputs/fred_synthetic_forecasting/trails_proxy_spatial_sweep.json)

## Which mechanism to change

Pixel recovery sets the shortest interval at which the same pixel can fire again. Frame sampling determines which blade crossings the simulator can observe at all. The original source frames are 8.33 ms apart at 120 Hz, which is longer than the median real opposite-polarity interval. For rotor studies, use 3D rendering or genuine high-speed source footage at several samples per blade passage. Interpolating source frames can place crossings between observed intensities. It cannot observe a blade that passed entirely between frames.

A UAV center moving at 200 px/s travels about **0.02 px during 100 µs** and **20 px during a 100 ms stack**. The first interval is relevant to repeated firing at a single pixel and to the much faster blade edges. The second directly affects the visible length of a target trail.

Photoreceptor response provides another mechanism. Prophesee documents delayed OFF activity in low light on this IMX636 and treats it separately from the refractory bias. The experimental falling-response filter applies a longer time constant at darker intensities and leaves rising intensity prompt. A controlled contrast-step capture at several measured light levels could estimate separate ON and OFF responses and show which part of the residual trail comes from the sensor. [Prophesee IMX636 FAQ](https://docs.prophesee.ai/stable/faq.html#what-is-the-root-cause-of-tail-effect-or-the-delayed-response-observed-for-negative-polarity-events-in-low-light-conditions-with-imx636-sensor), [v2e sensor model](https://openaccess.thecvf.com/content/CVPR2021W/EventVision/papers/Hu_v2e_From_Video_Frames_to_Realistic_DVS_Events_CVPRW_2021_paper.pdf)

## Annotation footprint and alignment

FRED's cleaned annotations are substantially larger than the recent event footprint. Among 275 of 360 windows with a distinct target signal, the central 90% of the event cloud spanned a median **49% of the annotated width and 29% of the height**. The typical annotation was 35 × 28 px. The estimated median margin was about 10 px per side in either direction. Event support measures visible brightness changes, so it only covers the portion of the UAV generating events.

The four native label policies below use the same event packets on 357 anchors from seven 5 kHz simulator clips. The padded policies increase width by 6% and height by 20%, within the range of the existing relative-pose experiment. The sweep unions projected bounds over the trailing 33.3 ms.

| Labels | Median event footprint as fraction of box width / height | Median fraction of nearby target events inside the box |
|---|---:|---:|
| FRED cleaned | 49% / 29% | 99.5% |
| Native instantaneous | 83% / 83% | 90.0% |
| Native padded instantaneous | 78% / 69% | 95.4% |
| Native swept | 66% / 71% | 100% |
| Native padded swept | 63% / 59% | 100% |
| FRED-fitted, retimed region export | 71% / 25% | 97.8% |

Use the FRED-fitted labels for forecasting. The native sweep is a useful control for coverage. The `--target-scale-xy` capture option adjusts how much of a sampled annotation the rendered UAV occupies while preserving the box labels. [Box comparison figure](../../outputs/fred_synthetic_forecasting/box_margin_comparison.png), [FRED annotation method](https://arxiv.org/html/2506.05163v1#S3.SSx3), [FRED footprint audit](../../outputs/fred_synthetic_forecasting/box_footprint_fred.json), [Native label audit](../../outputs/fred_synthetic_forecasting/box_footprint_native.json)

The midpoint of the ON and OFF event positions along motion was ahead of the FRED annotation by an amount equivalent to **23.5 ms** at the fitted box speed. The fitted-region simulator gave **−16.4 ms**. Adding **40 ms** to the simulator's annotation clock moved that median to **+19.7 ms** with the same RAW stream. This measures a position offset across the event and annotation signals. Silhouette asymmetry, annotation placement, and sensing delays can all contribute. [Raw timing with fitted geometry](../../outputs/fred_synthetic_forecasting/trails_v7_val.json), [Retimed labels](../../outputs/fred_synthetic_forecasting/trails_v7_delayed_val.json)

The fast-response procedural airframes reached **1.051 ms** for the median opposite-polarity interval on the complete synthetic training sample. The export with crop-density calibration reached **1.035 ms** and retained a median **24.33 ms** event-center lead. Real FRED measured **1.006 ms** and **23.5 ms**. Both synthetic captures use 100 µs recovery and a 2.2 kHz source near the UAV. [Fast-response training timing](../../outputs/fred_synthetic_forecasting/trails_synthetic_v13_full_train.json), [Density-calibrated training timing](../../outputs/fred_synthetic_forecasting/trails_synthetic_v15_balanced_full_train.json)

[Trail comparison figure](../../outputs/fred_synthetic_forecasting/trail_comparison.png) · [Real event statistics](../../outputs/fred_synthetic_forecasting/trails_real_train.json) · [Simulator sweep](../../outputs/fred_synthetic_forecasting/trails_synthetic_sweep.json) · [Refined recovery sweep](../../outputs/fred_synthetic_forecasting/trails_refined_sweep.json) · [Target scale sweep](../../outputs/fred_synthetic_forecasting/trails_fit_sweep.json)

## Alignment in the final training cohort

The playback export preserves the saved clock. The ResNet18 and compact recipes place the label for each rendered pose 40 ms later on the clock. V8 spatial uses the original timestamps. The visual replay also follows a smoothed trajectory, while the labels retain their sampled box extent and annotation variation. An 8 ms overlay makes the time difference easier to see on fast clips. At 100 ms the cloud also includes older positions along the trail.

We sampled 180 matched training clips, with 60 each from the archive and the two continuation batches. Each clip supplied one anchor shared by all three recipes. The table measures the midpoint of the ON and OFF activity along the annotated direction of motion, relative to the box center interpolated at each event time. The time equivalent divides the measured displacement by the fitted box speed. Positive values indicate that events lead the box along the track. Windows require at least 50 px/s of motion and enough nearby activity in both polarities. The synthetic rows use 151 ResNet18, 153 spatial and 156 compact windows that passed those checks.

| Source | Configured label delay | Median event-center displacement | Median time equivalent |
|---|---:|---:|---:|
| Real FRED training audit | — | +4.21 px | +23.48 ms |
| Synthetic ResNet18 | +40 ms | +4.81 px | +25.64 ms |
| Synthetic spatial | 0 ms | −3.03 px | −16.02 ms |
| Synthetic compact CNN | +40 ms | +4.28 px | +22.89 ms |

The shifted recipes have median leads close to FRED in these audits. The spatial recipe has a median lag. The first playback export's coordinate error was independent of both effects and was confined to the viewer overlay. The audit uses the saved training annotations directly. [Synthetic matched-window audit](../../outputs/fred_synthetic_forecasting/ensemble_scaling/playback/alignment_audit.json) · [Real FRED audit](../../outputs/fred_synthetic_forecasting/trails_real_train.json)

## Reproduce the measurements

```powershell
$py = '.\.venv312\Scripts\python.exe'
$simPy = '..\uav_control\.venv\Scripts\python.exe'
$out = 'outputs\fred_synthetic_forecasting'
$cases = 10081, 10099, 10232, 10244 | ForEach-Object { "$out\synthetic_v3\scenarios\$_.yaml" }

& $py -m experiments.fred_synthetic_forecasting.trails --config "$out\real_events\config.yaml" --train --samples 360 --output "$out\trails_real_train.json"
& $simPy -u experiments\fred_synthetic_forecasting\trail_capture.py --scenarios $cases --output "$out\trail_sweeps" --high-rate 3000 --workers 2
& $simPy -u experiments\fred_synthetic_forecasting\trail_capture.py --scenarios $cases --output "$out\trail_refine_sweeps" --high-rate 3000 --workers 2 --refine
& $simPy -u experiments\fred_synthetic_forecasting\trail_capture.py --scenarios $cases --output "$out\trail_fit_sweeps" --high-rate 3000 --workers 2 --refine --fit-target-box
& $py -m experiments.fred_synthetic_forecasting.trails --sweep "$out\trail_sweeps" --output "$out\trails_synthetic_sweep.json"
& $py -m experiments.fred_synthetic_forecasting.trails --sweep "$out\trail_refine_sweeps" --output "$out\trails_refined_sweep.json"
& $py -m experiments.fred_synthetic_forecasting.trails --sweep "$out\trail_fit_sweeps" --output "$out\trails_fit_sweep.json"
& $py -m experiments.fred_synthetic_forecasting.box_footprint --config "$out\real_events\config.yaml" --train --samples 360 --output "$out\box_footprint_fred.json"
& $py -m experiments.fred_synthetic_forecasting.box_footprint --native 'D:\Datasets\UAVSimPoseValidationFast' --samples 360 --output "$out\box_footprint_native.json"
```
