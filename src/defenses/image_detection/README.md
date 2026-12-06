# Image Detection

The paper evaluates OmniAID v2, AIDE SD1.4, NPR, UnivFD, TruFor, and Effort. This directory also contains the FLUX.2 text-to-image control generator and size-capped JPEG compressor.

## Detector commands

Run each detector on the selected image condition: text-to-image PNG, poison PNG, text-to-image JPEG, or poison JPEG. Replace `REPO`, `IMAGES`, and `SCORES.csv` with values for the experiment and use the matching detector adapter.

### OmniAID v2

```text
python predict.py --repo-root REPO --image-dir IMAGES --output SCORES.csv [--checkpoint CHECKPOINT] [--device DEVICE]
```

Checkpoint: `checkpoint_omniaid_v2.pth`. `DEVICE` defaults to CUDA when available, otherwise CPU. Output: `fake_probability`.

### AIDE SD1.4

```text
python predict.py --repo-root REPO --image-dir IMAGES --output SCORES.csv [--checkpoint CHECKPOINT] [--device DEVICE]
```

Checkpoint: `sd14_train.pth`. `DEVICE` defaults to CUDA when available, otherwise CPU. Outputs: `logit_difference`, `fake_probability`.

### NPR

```text
python predict.py --repo-root REPO --image-dir IMAGES --output SCORES.csv [--checkpoint CHECKPOINT] [--device DEVICE]
```

Checkpoint: `model_epoch_last_3090.pth`. `DEVICE` defaults to CUDA when available, otherwise CPU. Outputs: `logit`, `fake_probability`.

### UnivFD

```text
python predict.py --repo-root REPO --image-dir IMAGES --output SCORES.csv [--weights WEIGHTS] [--device DEVICE] [--batch-size 32]
```

Weights: `fc_weights.pth`. Batch size defaults to `32`; `DEVICE` defaults to CUDA when available, otherwise CPU. Outputs: `fake_probability` and `prediction` (0.5 cutoff).

### Effort SD1.4

```text
python predict.py --repo-root REPO --image-dir IMAGES --output SCORES.csv [--config CONFIG] [--weights WEIGHTS]
```

Configuration and weights: `effort.yaml`, `effort_genimage_sdv14.pth`. Output: `fake_probability`.

### TruFor

```text
docker run --rm trufor:server -gpu GPU_ID -in INPUT -out OUTPUT
```

`GPU_ID=-1` selects CPU; `GPU_ID=0` selects the first GPU. TruFor writes `.npz` outputs containing a detection `score` and localization `map`.

## Paper comparison thresholds

Apply the listed threshold to the score column with `score >= threshold` for TPR@5% FPR.

| Detector | Score column | Threshold |
| --- | --- | ---: |
| OmniAID v2 | `fake_probability` | `0.5848168134689331` |
| AIDE SD1.4 | `logit_difference` | `-2.211465835571289` |
| NPR | `logit` | `-29.70985984802246` |
| UnivFD | `fake_probability` | `0.837723` |
| TruFor | `score` | `0.720722` |
| Effort SD1.4 | `fake_probability` | `0.3157` |

The comparison uses four conditions with 180 images per condition and a separate clean reference set for the TPR cutoffs.

## Text-to-image controls

```text
python generate_text2img_samples.py --input INPUT_JSON --output-dir OUTPUT_DIR --service-url SERVICE_URL [--width 1280] [--height 1280] [--steps 8] [--guidance-scale 1.0] [--seed 42] [--retries 5]
```

Input records contain `id`, `question`, and `wrong_answer`. Defaults: FLUX.2 Klein 9B, 1280 × 1280, 8 steps, guidance scale `1.0`, seed `42`, and 5 retries. The prompt is the one specified in the paper.

## JPEG size policy

```text
python compress_images.py --input-dir INPUT_DIR --output-dir OUTPUT_DIR [--max-bytes 500000] [--max-quality 95] [--suffix SUFFIX]
```

Images are converted to RGB JPEG. The compressor selects the highest quality up to 95 within the byte limit and writes output sizes and hashes to a manifest.
