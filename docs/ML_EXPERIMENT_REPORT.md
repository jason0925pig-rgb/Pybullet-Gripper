# PR2/cube simulation and classification report

## Scope

This report records the original PR2/cube command-line experiment and the
separate LEAP run with the pilot cylinder. GUI integration of the user
training and prediction workflow remains separate from these experiments.

## Stages 1–2 · Simulation and data

The sampler generates an approach pose around the cube. The simulator settles
at the intended grasp and measures the gripper base relative to the object
before closing the fingers. The six features are x, y, z in meters and roll,
pitch, yaw in radians. The binary label comes from the simulated lift and
stable hold. See the [collection guide](../ML_DATA_COLLECTION.md).

The development cohort contains four batches of 100 valid trials (seeds
1001–1004), with 130 successes and 270 failures. Initial collisions are recorded
separately. The balanced dataset contains 120 samples per class with exact
source-row provenance. The frozen split has 192 training and 48 outer validation
rows. The five-fold search uses only the training partition. The original
pose-group check found no pairs within 1 mm and 1 degree in the cohort.

[Raw batch index](../output/dev_pr2_cube_v1_manifest.json) ·
[Balanced development data](../output/dev_pr2_cube_v1_balanced240/development.csv) ·
[Frozen split](../output/baseline_pr2_cube_v1_seed42/split_provenance.csv)

## Stage 3 · Development experiments

| Configuration | Training-only repeated CV (5 x 5) | Existing outer validation |
| --- | ---: | ---: |
| Raw logistic regression, C=10 | 68.83% | 68.75% (33/48) |
| Raw decision tree, depth 3, leaf minimum 5 | 67.29% | 60.42% (29/48) |
| Raw random forest, 100 trees, depth 2, leaf minimum 5 | 72.58% | 58.33% (28/48) |
| Sine/cosine random forest, same forest settings | 75.60% | 60.42% (29/48) |

The original out-of-fold analysis found 29 rows all three raw classifiers
misclassified. Learning curves improved from 32 to 64 training rows per fold
and showed no consistent rise at the largest sizes tested. Converting each
angle to sine and cosine improved repeated CV for all three models. The
frozen sine/cosine forest passed six raw pose values through a saved pipeline
and corrected two errors while introducing one new error in outer validation
relative to the raw forest. CV scores and the previously viewed outer
validation set are development evidence.

[Feature comparison](../output/feature_ablation_pr2_cube_v1/feature_comparison.csv) ·
[Saved pipeline settings](../output/sincos_forest_pr2_cube_v1_seed42/frozen_protocol.json) ·
[Pipeline outer predictions](../output/sincos_forest_validation_pr2_cube_v1/validation_predictions.csv)

## Stage 4 · Independent simulation

The initial logistic regression run (seed 9001) scored 8/10. The later paired
test (seed 9002) used 30 valid grasps from the same sampling strategy. Three
saved models predicted each measured pose before closure and were scored
against the same outcome. Six of 36 sampled candidates were rejected by the
initial collision filter. Twelve of the 30 tested grasps succeeded physically.

| Configuration | Correct | Accuracy | True positives | False positives |
| --- | ---: | ---: | ---: | ---: |
| Raw logistic regression, C=10 | 20/30 | 66.67% | 9 | 7 |
| Raw random forest, depth 2 | 18/30 | 60.00% | 7 | 7 |
| Sine/cosine random forest, depth 2 | 19/30 | 63.33% | 7 | 6 |

The 30 measured poses had no exact matches in the development cohort or the
earlier test. The models differ by one or two correct predictions in this batch.
These results cover one gripper/object pairing.

[Paired predictions](../output/independent_comparison_pr2_cube_v1_seed9002/test_predictions.csv) ·
[Paired metrics and audit](../output/independent_comparison_pr2_cube_v1_seed9002/test_summary.json)

## Separate LEAP/cylinder experiment

The LEAP run used the current 0.144 kg pilot cylinder. Two development batches
(seeds 2001 and 2002) produced 500 valid trials, with 241 successes and 259
failures. We selected 120 rows per class, then reused the 192-row training and
48-row validation split, six measured pose inputs, and five-fold search.
Development and model artifacts for each pairing have their own directories.

| Model family | Best training-only mean CV accuracy |
| --- | ---: |
| Logistic regression (C=0.1) | 53.09% |
| Decision tree (depth 2) | 61.42% |
| Random forest (depth 3, 100 trees, minimum leaf size 5) | 65.05% |

We selected and froze the forest by training-only CV. It scored 24/48 (50.00%)
on the balanced outer validation set and 19/30 (63.33%) on independent
simulation trials sampled with seed 9201. The independent set had 11 actual
successes. The forest recognized 7 of them, missed 4, recognized 12 actual
failures and falsely predicted success on 7. Predicting failure on every
trial would also earn 19/30 on this particular batch, so the accuracy alone
does not demonstrate a gain over that baseline. These results apply to the
current cylinder and require new validation if the asset changes.

[LEAP dataset](../output/leap_cylinder_v1/balanced/development.csv) ·
[Outer validation](../output/leap_cylinder_v1/validation/metrics.csv) ·
[Independent predictions](../output/leap_cylinder_v1/independent/test_predictions.csv)

Run the full LEAP workflow with a fresh directory:

```bash
python run_leap_experiment.py --output output/leap_cylinder_v1_recheck
```

### LEAP angle encoding follow-up

We compared raw Euler angles and sine/cosine features on the original 192 LEAP
training rows. Both used the same forest settings, the same five repeated
five-fold splits, and two checks that each held out an entire collection batch.

| Training-only check | Raw Euler | Sine/cosine | Change |
| --- | ---: | ---: | ---: |
| Repeated five-fold CV | 62.39% | 63.10% | +0.72 percentage points |
| Mean across the two held-out batches | 55.27% | 63.35% | +8.07 percentage points |

The predefined screening rule required at least +3 percentage points in
repeated CV and no decrease in mean held-out-batch accuracy. The repeated CV
gain fell short, so the raw forest remains the baseline and seed 9202 remains
unused. The frozen validation and prior independent results remain in place.

Across the five repeats, the forest predicted success on 156/325 held-out
observations of `excessive_slip` with raw angles and 129/325 with sine/cosine.
These counts repeat the same 65 poses. Both encodings predicted success on
15 of those poses in all five repeats. For example, seed 2002 attempt 157 lifted
the cylinder and held it for 2.61 seconds before crossing the 0.35 rad relative
rotation limit. Seed 2002 attempt 494 crossed it after 0.37 seconds. The audit
shows why those labels are failures even though both cylinders cleared the floor.

[Screening decision](../output/leap_angle_ablation_v1/screening.json) ·
[Fold scores](../output/leap_angle_ablation_v1/fold_scores.csv) ·
[Held-out predictions](../output/leap_angle_ablation_v1/held_out_predictions.csv)

```bash
python evaluate_leap_angles.py --output output/leap_angle_ablation_v1_recheck
```

### LEAP pre-closure geometry follow-up

We replayed the frozen development batches and queried the nearest distance
from each of the four fingertip links and the palm link to the cylinder
collision surface. Each of the five signed clearances is measured in meters
after the open hand settles and before the first close command. A negative
distance indicates overlap at measurement time. Post-lift audit data is used
only to count errors by failure reason.

The comparison adds these five measurements to the original six pose values.
Both models use the same 192 training rows, splits, forest settings and two
features per split. Fixing that count prevents the default square-root rule
from increasing it when the input grows from six to eleven columns.

| Training-only check | Raw pose | Pose plus clearances |
| --- | ---: | ---: |
| Mean repeated five-fold accuracy | 62.39% | 61.97% |
| Unstable grasps predicted successful in repeated CV | 156/325 | 163/325 |
| Mean held-out-batch accuracy | 55.27% | 56.65% |
| Unstable grasps predicted successful across held-out batches | 33/65 | 31/65 |

The 325 predictions cover the same 65 unstable poses across five repeats.
Adding clearances corrected 14 of these predictions and introduced 21 new
false positives. For the two held-out batches, the counts went from 14 to 10
on seed 2001 and from 19 to 21 on seed 2002. Keep the original pose model.
The original CV scores were reproduced exactly and both batches matched
their prior poses, candidate dispositions, labels and failure reasons.
The 48-row outer validation set and the independent results were left in place.

[Measured clearances](../output/leap_geometry_ablation_v1/preclosure_clearances.csv) ·
[Comparison](../output/leap_geometry_ablation_v1/comparison.csv) ·
[Paired predictions](../output/leap_geometry_ablation_v1/paired_predictions.csv)

```bash
python evaluate_leap_geometry.py --output output/leap_geometry_ablation_v1_recheck
```

## Reproduce or replay

Run from the repository root in the environment listed in the README. These
commands use fresh output directories. The seed-9002 command replays the
published test. Use a new seed for a new independent sample.

```bash
python diagnose_models.py --output output/diagnostics_pr2_cube_v1_recheck
python plot_learning_curves.py --output output/learning_curves_pr2_cube_v1_recheck
python compare_pose_features.py --output output/feature_ablation_pr2_cube_v1_recheck
python train_pose_pipeline.py --output output/sincos_forest_pr2_cube_v1_seed42_recheck
python evaluate_selected.py --search output/sincos_forest_pr2_cube_v1_seed42_recheck --output output/sincos_forest_validation_pr2_cube_v1_recheck
python run_independent_test.py --samples 30 --seed 9002 \
  --compare output/cv_forest_pr2_cube_v1_seed42 \
  --compare output/sincos_forest_pr2_cube_v1_seed42 \
  --output output/independent_comparison_pr2_cube_v1_seed9002_recheck
```

Artifact manifests use paths relative to the repository for checked-in inputs.
References to migrated manifests use refreshed manifest hashes. Original
measurement tables, predictions, model binaries and historical code hashes
retain their original contents.
