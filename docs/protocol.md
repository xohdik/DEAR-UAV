# Experimental protocol

## Data and scope

Each annotation retains its original line number, pixel box, score, class, truncation and occlusion. Preparation drops exact duplicate rows within an image and boxes of nonpositive area. Rows with score 1 and class 1 through 10 become targets. Remaining valid regions are retained for background exclusion. A small target has original area below 1,024 square pixels.

The detector sees the original training split. Restoration sampling excludes all members of repeated RGB groups and filename prefixes shared by training and validation. A prefix is the part before the first underscore and is only a proxy for scene identity. The procedure leaves 6,170 training and 518 validation sources. It excludes three training smoke-test sources, draws 96 pilot images with seed 2026 and adds 864 with seed 20261227. On validation, 64 sources were used for monitoring and 454 for evaluation. The 1,610 test-dev sources are a separate evaluation population.

Rain uses nested seeded streak masks. Fog uses relative depth normalized between the second and 98th percentiles. Low light uses a linearized signal with exposure attenuation, Poisson noise and Gaussian read noise. The source key includes its original split and filename. Changing that key changes the sampled corruption.

## Training

The detector remains frozen. Each unpadded RGB input is resized to a longest side of 800 pixels. The restorer predicts a residual and a sigmoid gate. It adds their pointwise product to the input and clips to [0, 1]. Zero initial residual weights give identity output. Centered padding to 800 × 800 uses 114/255 immediately before YOLO inference.

For each target, evidence is the maximum product of its class probability and box IoU across decoded candidates before suppression. The teacher penalizes positive clean-to-restored evidence gaps on targets whose evidence declined under degradation. Small targets have weight two and the remaining targets weight one. The objective includes image L1 error and clean identity L1 error, each scaled by 0.1. Candidate selection is detached. Gradients through selected scores and boxes update the restorer.

During fine-tuning, protection uses the degraded candidate index for each target with score at least 0.25 and IoU at least 0.50. The class and localization losses allow decreases of 0.01. Background candidates lie fully inside the image and avoid both annotated targets and ignored regions. Their score ceiling is the smaller of 0.25 and the degraded score plus 0.01. The loss averages the largest 32 positive-part violations, or all candidates when fewer are available. The pilot-derived coefficients and constant offsets are frozen in [protocol.py](../dear_uav/protocol.py). The offsets affect the displayed loss and leave its gradient unchanged.

| Arm | Optimization |
|---|---|
| input | No restoration |
| teacher | 25,920 updates across all nine variants per source, Adam at 0.0001 |
| base | Continue the teacher objective on severe variants |
| fixed | Add all three protection terms at full strength |
| uniform | Apply two-thirds of the protection weight on each weather type |
| skip_fog | DEAR-UAV. Apply full protection to rain and low light. Fog still contributes the base loss |
| aod | Train an adapted five-convolution network directly on paired pixel MSE |

The four fine-tuned arms start independently from the same teacher for each seed. Each uses 2,880 updates with a fresh Adam optimizer at 0.00002. AOD uses both schedules and resets Adam at the boundary. Each update uses one pair and a gradient norm limit of one. The n96 and n960 schedules preserve the sequence of weather types and severity levels. Each n96 source occurs ten times as often. The matched n96 control differs from the original short pilot.

## Evaluation

For YOLO, class-aware multi-label NMS uses IoU 0.70 and a limit of 600 predictions. It runs separately at confidence 0.001 for AP and 0.25 for event accounting. The evaluator uses the pinned Ultralytics matcher and AP routine over ten classes and ten IoU levels from 0.50 through 0.95. These are local evaluations on the labeled test-dev split. They should be distinguished from official challenge leaderboard scores.

Events use descending confidence, same-class one-to-one matching at IoU 0.50. For an annotated object, let C, D and R indicate a match in clean untreated, degraded untreated and restored images, respectively.

- Recovery requires C and R with no D.
- Loss requires C and D with no R.
- Net equals recoveries minus losses. Small net restricts both counts to small objects.
- Extra U is the change in unmatched prediction count relative to untreated input. It can include predictions on ignored regions.
- Clean loss counts original clean matches lost after processing clean images.

The weather AP estimate averages the three weather AP values and the three fitted restoration seeds. Event counts sum over weather and average over seeds. Each bootstrap draw samples source indices with replacement, keeping all conditions, variants and seeds together. AP is recomputed after resampling. Each draw averages the nine paired differences between DEAR and uniform. Percentiles 2.5 and 97.5 give the interval conditional on the three fitted seeds.

## Included records and boundaries

- [scale.csv](../results/scale.csv) holds the long-schedule validation results by seed, group and arm.
- [validation_paired_sums.csv](../results/validation_paired_sums.csv) contains one row per validation source in sorted source order, with no image identifiers. Each row sums n960 DEAR minus uniform event differences across three seeds and three weather types. The quick check divides by three and draws 3,000 multinomial source counts with seed 42.
- [testdev.csv](../results/testdev.csv), [AP contrasts](../results/testdev_ap_contrasts.csv), [event contrasts](../results/testdev_events.csv) and [the primary interval](../results/testdev_primary.csv) contain reported test-dev summaries. Values have the precision of the original reports.
- [RT transfer](../results/rt_transfer_960.csv) and [forward cost](../results/forward_cost.csv) record the original secondary experiments.

The release focuses on the long-schedule study and held-out endpoint. It does not reconstruct every exploratory ablation, oracle or figure. The original data, fitted checkpoints and full score archives are outside this repository. Decoder versions, GPU kernels, detector retraining and source order can affect the final numbers. Compare hashes when reusing artifacts and report newly estimated results separately.
