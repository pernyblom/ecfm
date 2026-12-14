# Which UAV events change the forecast?

[Interactive heatmaps](results/heatmaps.html) | [Static examples](results/heatmaps.png) | [Protocol and reproduction](METHODS.md) | [Result tables](results/)

**Spatial event counts helped the trained models, but the evidence for an RPM explanation is weak.** Log counts gave the lowest average endpoint error on FRED. The margin over a matched binary stack was small and depended on the recording mix. After FRED training, a probe could distinguish simulated speed changes more often with log counts than with binary inputs. Removing blades or breaking the link between speed and motion gave little evidence that the forecast benefited from that information.

I would keep log counts as the main representation and the binary stack as its control. For a study specifically about RPM, I would collect synchronized per-motor speed and part visibility on a subset of real flights. The simulated sensor response was enough to reverse the sign of the count-speed relationship.

## Forecast accuracy on FRED

Each forecast uses 12 observed boxes and predicts 24 future boxes. The image branch sees only the last 100 ms of events in a 64 x 64 native-resolution crop. This deliberately changes the [base experiment](../README.md)'s longer, lower-resolution input to retain fine detail. Each learned result averages three separately trained models before scoring. The six image models share the same Kalman residual architecture, training anchors and seeds.

The test set contains **101,937 windows from 47 recordings**, including 3,246 empty crops. FDE is center error after 800 ms. ADE averages center error over all 24 steps. Lower errors and higher mean box IoU are better.

| Input | FDE (px) | ADE (px) | Mean IoU |
|---|---:|---:|---:|
| Kalman alone | 95.01 | 43.22 | 0.314 |
| Learned residual with boxes alone | 68.62 | 32.29 | 0.328 |
| **Log counts, three time bins** | **62.33** | **29.03** | **0.356** |
| Peak-normalized counts, same bins | 62.71 | 29.35 | 0.352 |
| Binary occupancy, same bins | 63.24 | 29.33 | 0.351 |
| Time surface | 63.29 | 29.40 | 0.351 |
| CSTR3 fixed, mean times and count | 64.21 | 30.10 | 0.347 |
| CSTR2, mean times alone | 64.32 | 30.06 | 0.348 |

All six event inputs improved on the learned box baseline. Log counts reduced error by **6.29 px** (95% interval 4.34 to 8.28). The tightest comparisons isolate count information within one encoding family. Log counts minus binary was **-0.91 px** (-1.77 to +0.04), peak counts minus binary was -0.53 (-1.63 to +0.54), and CSTR3 minus CSTR2 was -0.10 (-0.85 to +0.58). Each interval includes zero. [Paired results](results/test.csv) and [individual seeds](results/seeds.csv) give the full comparisons.

Intervals use 5,000 paired bootstrap draws of recordings or replay scenes, keeping trained models fixed. Overlapping windows stay together. Results are exploratory, including subgroup and sensor checks. Intervals are pointwise.

### Where the average changes

The log stack beat binary for all three matched seeds. Its ensemble advantage survived dropping any one recording, but weighting each recording equally changed the difference to +0.07 px. [Recording results](results/recordings.csv) and [weighting checks](results/sensitivity.csv) show why the target population matters.

| Test subset | Windows | Log minus binary FDE (px), 95% interval |
|---|---:|---:|
| [Existing cleaned tracks](results/cleaned.csv) | 75,975 | -1.54 [-2.51, -0.58] |
| [Tracks converted from coordinates](results/converted.csv) | 25,962 | +0.93 [-0.74, +2.73] |
| [Box width below 32 px](results/small.csv) | 29,161 | -1.51 [-3.16, -0.15] |
| [Width 32 through 64 px](results/medium.csv) | 57,283 | -1.52 [-2.28, -0.72] |
| [Width above 64 px](results/large.csv) | 15,493 | +2.46 [+0.11, +4.60] |

The last group is wider than the crop. Truncation, recording conditions and label source can all vary with size. This comparison cannot isolate a physical size effect.

## Reading the heatmaps

[Open the offline viewer](results/heatmaps.html) to compare the same patch across six formats for one window from each real recording and 15 synthetic scenes. The upper image is the encoded input. Each square below it is a separate forward pass with an 8 x 8 patch erased and the box history held fixed. The centers are four pixels apart. The viewer also offers replay patches from separate renders with body or blades hidden.

**Endpoint movement** measures how far a patch deletion shifts the prediction. **Change in endpoint error** measures whether that shift helps or hurts. Red means deleting the patch hurt accuracy. Blue means it helped.

For example, in FRED 80 at 50.733 s, five formats have their largest movement at the same patch, starting at crop pixel (40, 28). Deleting it moves the log-count forecast 50.43 px and makes its error 37.75 px worse. The binary forecast moves 43.92 px and its error **improves** by 28.15 px. Two similar bright spots can have opposite consequences.

![Three FRED examples showing each encoded image and its patch deletion map on one shared scale](results/heatmaps.png)

### Does the format change where the model is sensitive?

Yes, to a degree. Across the 47 real examples, separately trained models using the same format had mean spatial correlations of 0.74 to 0.78. Each comparison uses different training seeds on both sides. A higher correlation means the pattern of movement across the 225 patches was more similar.

| Comparison | Same format, averaged over both | Across formats | Drop in correlation, 95% interval |
|---|---:|---:|---:|
| Log counts and binary | 0.761 | 0.717 | 0.044 [0.031, 0.057] |
| CSTR3 and CSTR2 | 0.755 | 0.734 | 0.022 [0.012, 0.032] |
| Log counts and time surface | 0.758 | 0.653 | 0.105 [0.087, 0.122] |
| Peak counts and CSTR2 | 0.776 | 0.610 | 0.167 [0.140, 0.195] |

The [agreement results](results/agreement.csv) suggest a shared spatial pattern with smaller differences from retaining counts than from changing encoding family. Shared empty regions can inflate correlations. The maps describe local sensitivity and cannot identify real propellers. Overlapping deletions also preclude adding the effects to get a part contribution.

## What changes on real events?

**Do the counts matter once the occupied pixels are known?** On 17,242 paired windows, I shuffled nonzero counts within each time bin while keeping active locations and the histogram unchanged. For CSTR3 I shuffled only its count channel. The [shuffle test](results/ablations.csv) increased endpoint error by **3.22 px** [2.29, 4.27] for log counts and **8.91 px** [6.97, 11.02] for peak counts. CSTR3 changed by -0.09 px [-0.42, 0.25]. The stacks used spatial count structure. It could reflect motion trails, edges or background as well as blades. Disturbing a trained network can hurt much more than retraining without that information.

**What about rapid polarity changes?** I matched frequently alternating pixels with other active pixels by raw event count and distance from the box center, then removed each set separately. The [paired analysis](results/matched.csv) covers 5,125 windows across 42 recordings with enough matches.

| Format | Remove cycling pixels, movement (px) | Remove controls, movement (px) | Extra movement, 95% interval (px) |
|---|---:|---:|---:|
| Log counts | 6.07 | 4.50 | +1.57 [0.92, 2.36] |
| Peak counts | 5.87 | 3.53 | +2.34 [1.76, 3.08] |
| Binary | 5.48 | 4.80 | +0.68 [0.19, 1.23] |
| CSTR3 | 7.23 | 5.79 | +1.44 [1.07, 1.85] |
| CSTR2 | 6.21 | 4.80 | +1.41 [1.10, 1.74] |
| Time surface | 5.49 | 5.91 | -0.42 [-0.85, -0.06] |

Log counts showed 0.89 px [0.53, 1.33] more of this extra movement than binary. **No format showed a clear extra accuracy cost** for deleting cycling pixels compared with controls. Cycling is an imperfect proxy. In the simulator there were 49.4 cycling pixels on average with the full UAV, 41.3 with blades alone, 16.2 with body alone and 3.0 with background alone. Occlusion and sensor response make these numbers nonadditive.

## Body versus blades in the simulator

Using the [synthetic forecasting study](../../fred_synthetic_forecasting/README.md), I rendered ten versions of each of 450 held-out scenes. The camera, path and box history stay fixed as parts disappear or rotor speeds change. The plot follows **FRED-trained** models from real evaluation into these replays.

![Forecast accuracy on FRED and movement and error changes when UAV parts disappear in the simulator](results/comparison.png)

| FRED-trained model | Hide body, movement (px) | Hide blades, movement (px) | Change in FDE hiding blades, 95% interval (px) |
|---|---:|---:|---:|
| Log counts | 63.83 | 6.21 | +0.19 [-0.60, 1.01] |
| Peak counts | 63.81 | 6.52 | +0.26 [-0.53, 1.04] |
| Binary | 59.96 | 8.71 | +0.16 [-1.03, 1.28] |
| CSTR3 | 61.42 | 7.13 | +0.52 [-0.61, 1.61] |
| CSTR2 | 63.08 | 9.32 | -0.01 [-1.28, 1.18] |
| Time surface | 62.46 | 8.87 | +0.27 [-0.89, 1.39] |

The [full replays](results/simulation.csv) point away from the hypothesis that count models react more to blades. Log counts moved **2.50 px less** than binary [1.62, 3.45] and CSTR3 moved **2.19 px less** than CSTR2 [1.19, 3.21] on blade removal. The real cycling test and synthetic part removal ask different questions and even give different orderings.

Two limitations matter here.

- **Visibility.** Body removal changed about four times as much raw count mass as blade removal (mean absolute differences summed over bins and pixels of 4,766 versus 1,188). Only [27 scenes](results/similar_input_change.csv) had substantial changes within a factor of two. There the log model moved 27.1 px for body and 19.3 px for blades. The blade/body ratio rose from 0.10 to 0.71 [0.49, 1.02]. Interpreting movement as a percentage of attention would be misleading.
- **Transfer.** FRED-trained event models scored 107.91 to 128.10 px FDE on fresh replays, worse than 75.43 px with boxes alone. Even removing the whole UAV improved the log model's error by 15.32 px on average. These scenes cannot establish that real propellers are useful or that a model treats them as noise.

### Where do the blade effects appear?

These five examples use the 80th percentile of blade-only counts in each airframe family. On the bottom row (Tello), the two brightest regions for hiding blades lie on either side of the main body response. The binary model moves more in both regions. In the second row, hiding blades barely changes the input despite activity in the blades-only render. The separate renders include background and surfaces revealed by occlusion. Local replacements can create seams, so the table above uses complete rerenders.

![Full, body-only and blades-only views and patch effects of hiding each part for log-count and binary models](results/parts.png)

### Does synthetic training change the conclusion?

I repeated all 21 fits on separate V15 training clips, holding out all 450 diagnostic scenes. The [transfer comparison](results/transfer.csv) uses the same anchors on both the archived events and the fresh full-UAV replays.

| Training data | Input | Archived V15 FDE (px) | Replay FDE (px) | Movement hiding body / blades (px) |
|---|---|---:|---:|---:|
| FRED | Boxes | 75.43 | 75.43 | 0 / 0 |
| FRED | Log counts | 106.44 | 110.89 | 63.83 / 6.21 |
| FRED | Binary | 110.09 | 112.24 | 59.96 / 8.71 |
| V15 | Boxes | 88.00 | 88.00 | 0 / 0 |
| V15 | Log counts | 84.11 | 83.48 | 59.23 / 4.93 |
| V15 | Binary | 82.38 | 83.11 | 53.58 / 6.94 |

The transfer problem was present even on archived events. With V15 training the log stack improved on its own box baseline by an uncertain 4.52 px [-0.46, 9.49] on replays. The [new removal tests](results/synthetic/simulation.csv) again showed less movement from hiding blades for log counts than binary, by 2.01 px [1.23, 2.92]. Hiding the body increased log-count FDE by 24.64 px [19.34, 30.33]. Hiding blades slightly improved it by 0.70 px [0.09, 1.30]. This small effect is one of many comparisons. The [27 scenes with similar input changes](results/synthetic/similar_input_change.csv) again showed a narrower movement gap. The training sample sizes and rendering settings differ between domains.

## Can the encoders distinguish relative rotor speeds?

For each scene I compared otherwise identical views at 0.8 and 1.2 times hover speed. A second test swapped the speeds of the two leftmost and two rightmost hubs, keeping total speed constant. A linear probe trained on frozen image features ranks pairs in held-out scenes. Chance is 50% with ties worth half. This measures the ability to order two controlled views, an easier task than estimating RPM from a single unknown flight.

| Encoder | FRED training, all faster | FRED training, side swap | V15 training, all faster | V15 training, side swap |
|---|---:|---:|---:|---:|
| Log counts | 63.4% | 58.8% | 65.2% | 61.0% |
| Peak counts | 55.9% | 56.6% | 60.1% | 66.8% |
| Binary | 52.4% | 53.2% | 60.7% | 56.3% |
| CSTR3 | 54.3% | 51.2% | 59.2% | 68.1% |
| CSTR2 | 51.2% | 53.0% | 54.6% | 65.9% |
| Time surface | 56.3% | 48.6% | 67.2% | 65.4% |

In [FRED-trained features](results/rpm.csv), log counts beat binary by 11.0 percentage points [5.6, 16.6] on common speed and 5.6 points [-0.7, 11.7] on the side swap. With [V15 training](results/synthetic/rpm.csv), time surfaces and CSTR2 also preserved speed information. Even without explicit counts, changes to occupied area and timing can distinguish speeds. A separate raw-event timing test with privileged candidate frequencies scored 69.6% and 67.8%.

### Does the forecast use the speed cue?

The simulator normally scales all rotor rates together with motion. Holding the rates at hover moved the FRED-trained log forecast 4.04 px. Changing only initial blade phase moved it 3.83 px. The difference was +0.21 px [-0.12, +0.56]. Fixing the speed changed FDE by -0.10 px [-0.57, +0.35] relative to the original and -0.66 px [-1.10, -0.22] relative to the phase control. For the V15-trained log model, fixed speed also slightly improved FDE (-0.35 px versus original). There is no consistent accuracy benefit here from coupling speed to motion.

The simulator prescribes the trajectory, with no thrust feedback. The artificial side swap tests visibility of an imbalance. Its sign has no designed relationship to the future path. Interpolation and the synthetic label delay also limit interpretations of forecast accuracy. These controls leave open whether naturally occurring, independently varying motor speeds predict real maneuvers.

### Does higher speed mean more events?

**The answer reversed when I changed the simulated sensor.** In 96 matched scenes at 4,800 Hz, the higher raw count identified the faster view only 15.1% of the time with the nominal 180 microsecond falling response, versus 89.6% with an instantaneous response. Doubling the source rate preserved that reversal. An inverse relationship still contains information. A rule that assumes a fixed direction needs real camera calibration.

![Raw event count ordering for two sensor responses and two rendering rates](results/response.png)

The [sensor checks](results/sensor.csv) were added after seeing an inverse trend. Real FRED windows in this study have neither synchronized motor telemetry nor part masks. The most useful follow-up would test whether motor imbalance predicts future acceleration **after accounting for box history and body motion**, then compare that gain to the same experiment with imbalances shuffled within matched flight conditions.
