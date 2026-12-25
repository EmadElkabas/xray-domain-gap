# X-ray domain gap: finding metal screws across image styles

The same X-ray scene can look very different depending on how the image is acquired and processed.
This project trains a detector on **one** image style, measures how much accuracy it loses on
others, and tests ways to close that gap.

**The screws are simulated. Nothing here has been tested on real X-rays with metal implants.**

![Detections of three models in four image styles](results/figures/detections.png)

*Green = true position, red = detection. This is one example scene; the tables below are the
evidence.*

![The same scene in different styles](results/figures/domains.png)

## Main results

1. **Random contrast, brightness and noise in training help on most styles, but not when metal turns
   dark.** On raw intensity images, `contrast` is worse than the baseline in all 3 seeds
   (0.169 vs 0.519 mAP). A possible reason is that it learns more firmly that metal is bright.
2. **Converting raw intensity back to the log domain closes that gap without retraining**
   (`contrast`: 0.169 to 0.974). It only works if the image type and its scaling are known.
3. **`invert` and `robust, no exp` have the best worst case** (0.932 and 0.933). The difference
   between them is within the seed spread.
4. **More augmentation did not mean better generalisation.** `robust` drops to 0.883 on the unseen
   blur + scatter style. The cause is the exp(-kx) curves, not CLAHE as first assumed.
5. **On the unseen style, models mostly miss screws** rather than draw inaccurate boxes.
6. **mAP can hide false alarms.** The baseline scores 0.901 on processed images, yet gives about
   5 false detections per X-ray without screws.

## Method

- **Images:** 1–4 titanium screws are added to healthy chest X-rays with the Beer-Lambert law and
  photon noise. The boxes come from the simulation.
- **Split by patient:** 1119 training, 128 validation and 234 test images, 640 x 640 pixels.
- **Detector:** pretrained YOLOv8n, 30 epochs, batch size 16, 3 seeds per model.
- **All models train only on the unprocessed style.** All test sets contain the same 234 scenes.
- Values are the mean of 3 seeds, with the lowest and highest seed in brackets.

| Test set | What it is |
|---|---|
| unprocessed | line integral (log domain), metal is bright; the training style |
| processed | local contrast enhancement (CLAHE) |
| low_dose, dose_30 | 300 and 30 photons per pixel instead of 20,000 |
| intensity | raw intensity before the log, metal is dark |
| intensity_log | intensity images converted back with -log(I)/6 before detection |
| inverted | negative of the unprocessed image |
| unseen | scatter and detector blur; not simulated in any model's training |

| Model | Training augmentation |
|---|---|
| baseline | YOLO default, colour changes off |
| contrast | baseline + random gamma, contrast, brightness and noise |
| invert | contrast + random negatives |
| robust | contrast + random negatives, exp(-kx) curves and CLAHE |
| robust, no CLAHE / no exp | robust with one ingredient removed |

## Accuracy

mAP@0.5:0.95 on images with screws. Higher is better.

| Test set | baseline | contrast | invert | robust | robust, no CLAHE | robust, no exp |
|---|---|---|---|---|---|---|
| unprocessed | 0.978 (0.977–0.979) | 0.974 (0.972–0.975) | 0.973 (0.971–0.975) | 0.971 (0.971–0.972) | 0.969 (0.965–0.972) | 0.972 (0.972–0.973) |
| processed | 0.901 (0.886–0.920) | 0.961 (0.958–0.964) | 0.950 (0.945–0.953) | 0.967 (0.966–0.968) | 0.951 (0.948–0.955) | 0.968 (0.965–0.969) |
| low_dose | 0.946 (0.943–0.950) | 0.972 (0.971–0.973) | 0.971 (0.969–0.972) | 0.970 (0.970–0.971) | 0.967 (0.963–0.970) | 0.971 (0.970–0.973) |
| dose_30 | 0.139 (0.121–0.149) | 0.933 (0.931–0.935) | 0.933 (0.922–0.940) | 0.946 (0.945–0.946) | 0.940 (0.937–0.943) | 0.948 (0.942–0.952) |
| intensity | 0.519 (0.459–0.578) | 0.169 (0.128–0.219) | 0.950 (0.945–0.957) | 0.968 (0.967–0.968) | 0.963 (0.961–0.965) | 0.952 (0.951–0.953) |
| intensity_log | 0.978 (0.977–0.979) | 0.974 (0.973–0.975) | 0.973 (0.971–0.976) | 0.972 (0.971–0.972) | 0.968 (0.964–0.971) | 0.973 (0.972–0.974) |
| inverted | 0.737 (0.718–0.772) | 0.528 (0.483–0.555) | 0.970 (0.968–0.972) | 0.968 (0.967–0.969) | 0.967 (0.965–0.970) | 0.969 (0.968–0.971) |
| unseen | 0.850 (0.832–0.870) | 0.947 (0.943–0.950) | 0.932 (0.924–0.943) | 0.883 (0.872–0.901) | 0.884 (0.852–0.909) | 0.933 (0.921–0.939) |

![Accuracy by style](results/figures/accuracy.png)

### Worst case per model

The test set with the lowest mean mAP, out of the 8 above.

| Model | Weakest test set | Mean mAP | Seed range |
|---|---|---|---|
| robust, no exp | unseen | 0.933 | 0.921–0.939 |
| invert | unseen | 0.932 | 0.924–0.943 |
| robust, no CLAHE | unseen | 0.884 | 0.852–0.909 |
| robust | unseen | 0.883 | 0.872–0.901 |
| contrast | intensity | 0.169 | 0.128–0.219 |
| baseline | dose_30 | 0.139 | 0.121–0.149 |

`contrast` has the highest score on the unseen style, but fails on raw intensity unless those images
are converted first.

## Why does `robust` drop on the unseen style?

One ingredient was removed at a time, with the same settings and 3 seeds each. Rule set before the
results: an ingredient counts as a cause only if removing it raises the unseen mean **and** all
3 seeds beat all 3 `robust` seeds.

- **Without CLAHE: no improvement** (0.884 vs 0.883). The original idea, that CLAHE makes the model
  depend on sharp edges, was wrong.
- **Without the exp curves: the drop disappears** (0.933, lowest seed 0.921, against a highest
  `robust` seed of 0.901). The price is lower accuracy on raw intensity (0.952 vs 0.968).

This shows which ingredient is responsible, not why it hurts.

![Accuracy on the unseen style](results/figures/unseen.png)

### Missed screws or inaccurate boxes?

Each real screw in the unseen images, using detections with confidence 0.25 or higher: found
(IoU of at least 0.5), inaccurate box (IoU 0.1–0.5) or missed (IoU below 0.1).

| Model | Found (recall) | Inaccurate box | Missed | Mean IoU of found screws |
|---|---|---|---|---|
| baseline | 0.842 (0.817–0.861) | 0.000 (0.000–0.000) | 0.158 (0.139–0.183) | 0.930 (0.927–0.932) |
| contrast | 0.978 (0.975–0.982) | 0.001 (0.000–0.002) | 0.021 (0.018–0.023) | 0.957 (0.957–0.958) |
| invert | 0.953 (0.940–0.975) | 0.002 (0.002–0.002) | 0.045 (0.023–0.059) | 0.956 (0.954–0.958) |
| robust | 0.880 (0.838–0.911) | 0.001 (0.000–0.002) | 0.119 (0.089–0.160) | 0.946 (0.944–0.947) |
| robust, no CLAHE | 0.862 (0.802–0.900) | 0.002 (0.002–0.004) | 0.136 (0.098–0.196) | 0.949 (0.946–0.954) |
| robust, no exp | 0.964 (0.931–0.980) | 0.001 (0.000–0.002) | 0.035 (0.018–0.068) | 0.953 (0.953–0.954) |

- **Almost every failure is a missed screw.** Inaccurate boxes are at most 0.4% of screws.
- `robust` misses about 12% of screws; without the exp curves it misses about 3.5%.
- Boxes on found screws are also slightly looser than in the training style, where the mean IoU is
  about 0.97 for every model. This costs some mAP too.
- "Missed" includes screws detected with a confidence below 0.25.

## False alarms on X-rays without screws

False detections per image on the same 234 X-rays with no screws added, at confidence 0.25.
Lower is better. The two ablation models were not part of this test.

| Test set | baseline | contrast | invert | robust |
|---|---|---|---|---|
| unprocessed | 0.004 (0.004–0.004) | 0.030 (0.013–0.047) | 0.017 (0.009–0.034) | 0.016 (0.013–0.021) |
| processed | 5.305 (3.628–7.744) | 0.051 (0.030–0.073) | 0.021 (0.013–0.034) | 0.016 (0.013–0.017) |
| low_dose | 0.934 (0.671–1.179) | 0.028 (0.009–0.051) | 0.009 (0.004–0.013) | 0.024 (0.021–0.030) |
| dose_30 | 4.531 (2.585–7.487) | 0.026 (0.021–0.030) | 0.019 (0.013–0.026) | 0.046 (0.043–0.047) |
| intensity | 2.306 (1.654–2.850) | 0.162 (0.103–0.252) | 0.046 (0.030–0.056) | 0.011 (0.009–0.017) |
| intensity_log | 0.004 (0.004–0.004) | 0.031 (0.013–0.051) | 0.017 (0.009–0.034) | 0.017 (0.013–0.021) |
| inverted | 0.964 (0.051–2.744) | 0.034 (0.030–0.038) | 0.010 (0.004–0.013) | 0.009 (0.004–0.013) |
| unseen | 0.001 (0.000–0.004) | 0.024 (0.013–0.030) | 0.006 (0.000–0.017) | 0.000 (0.000–0.000) |

- **All three augmented models give far fewer false alarms than the baseline** on processed,
  low-dose and intensity images.
- **`robust` has more false alarms than `contrast` and `invert` on dose_30**: 0.046 per image,
  against 0.026 and 0.019. These are small counts, about 11 in 234 images against 6 and 4.
- On the training style, the baseline has the fewest false alarms.
- **These numbers depend on the 0.25 threshold.** A higher threshold gives fewer false alarms but
  misses more screws. Other thresholds were not tested.

![False alarms](results/figures/false_alarms.png)

## Can the drop be predicted without labels?

The distance between the features of familiar and new images was compared with the mAP. The rank
correlation for deep features is -0.88 for `contrast` and -0.93 for `invert`, but only -0.38 for the
baseline (not significant, p = 0.35). This is preliminary: 8 test sets, one seed per model, and
`robust` was not included.

## Limitations

- **Simulation only.** The screws, noise, blur and scatter are simplified models. Results on real
  X-rays may differ.
- **Little variety.** All screws share one basic shape and material, and there are no other metal
  objects such as wires, plates or pacemakers.
- **Simple backgrounds.** They are already processed chest X-rays, treated as if they were raw line
  integrals. They come from one public dataset of children.
- **The task is easy.** mAP@0.5 is about 0.99 in many cases, so small differences mean little.
- **Only 3 seeds.** The ranges show the spread but are not confidence intervals.
- **Only one unseen style.** Blur and scatter were tested together at one strength.
  Processed, intensity and inverted images resemble the training augmentation of `robust`.
- **Reused test images.** All tests, including the one without screws, use the same 234 X-rays.
- **`invert` was judged the safest model from these same test results.** This choice needs
  confirmation on new data.
- **Every training image contains at least one screw.** The models never saw a screw-free X-ray in
  training, which may affect the false alarms.
- **The log conversion is a best case.** It uses the exact scaling from the simulation.

## Run it

Run everything from the project folder. Training needs an NVIDIA GPU; install the PyTorch version
that matches it first. The dataset download path is set in `src/get_data.py` and
`src/make_dataset.py`; change it for your computer.

```
pip install -r requirements.txt
python src/make_dataset.py                                  # replaces the data folder

python src/train.py --style none --name baseline --seed 0   # one run; see the names below
python src/evaluate.py --name baseline                      # once per run
python src/summary.py

python src/robustness.py                                    # dose and inverted test sets
python src/compare_fixes.py --create                        # accuracy of all models
python src/worst_case.py
python src/recall.py
python src/false_alarms.py
python src/gap_without_labels.py
python src/result_figures.py --show
python -m pytest
```

The comparison scripts expect 18 trained models in `runs/`. Trained models and images are not
included in the repository.

| `--style` | `--name` for seeds 0, 1, 2 |
|---|---|
| none | baseline, none_s1, none_s2 |
| contrast | contrast, contrast_s1, contrast_s2 |
| invert | invert, invert_s1, invert_s2 |
| robust | robust, robust_s1, robust_s2 |
| robust_noclahe | robust_noclahe_s0, robust_noclahe_s1, robust_noclahe_s2 |
| robust_noexp | robust_noexp_s0, robust_noexp_s1, robust_noexp_s2 |

## Data

Chest X-rays: Kermany, Zhang and Goldbaum, *Labeled Optical Coherence Tomography (OCT) and Chest
X-Ray Images for Classification*, Mendeley Data (2018), CC BY 4.0, downloaded from
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). The images shown
here were modified by adding simulated screws and changing the image style.
