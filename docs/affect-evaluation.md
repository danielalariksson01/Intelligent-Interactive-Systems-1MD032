# Facial-affect model evaluation

This offline pipeline compares three FER-7 approaches on one fixed, held-out
test split:

1. A logistic-regression linear probe trained on frozen DINOv3 ViT-B/16 pooled
   embeddings.
2. `trpakov/vit-face-expression`, a ViT fine-tuned on FER2013.
3. `dima806/facial_emotions_image_detection`, another ViT FER-7 checkpoint.

The two classifier baselines can be replaced or extended using
`--classifier-model`. These are facial-expression classification models, not
validated measurements of a person's internal emotional state.

## Install

Install the base project and the optional evaluation dependencies:

```bash
python -m pip install -e '.[affect-eval,dev]'
```

DINOv3's Hugging Face model page requires accepting Meta's model terms and
sharing Hugging Face account information. Review those terms before use, then
authenticate with Hugging Face's CLI or `HF_TOKEN` in the environment. Do not
commit access tokens. Review the license and intended use of every selected
model and dataset before redistributing either.

## Prepare data

Provide pre-cropped face images and a CSV manifest. Keep dataset files local;
they are excluded from Git and Docker build context by default.

```csv
path,label,split,subject_id
faces/001.png,angry,train,person_001
faces/002.png,happy,train,person_001
faces/101.png,neutral,test,person_101
faces/102.png,sad,test,person_102
```

`path` is relative to `--image-root` (or to the manifest directory when the
option is omitted). The required columns are `path`, `label`, and `split`;
`subject_id` is strongly recommended. Supported labels are angry, disgust,
fear, happy, sad, surprise, and neutral (common variants such as `anger` and
`happiness` are normalized). Use the same label mapping and face-cropping
procedure for all models.

Assign splits before running evaluation and keep each person/session/video in
exactly one split. When `subject_id` is supplied, the loader rejects subjects
that appear in both train and test. Use a test set that was not used to train or
select any candidate model; in particular, avoid evaluating a FER2013-trained
baseline on FER2013 test data and presenting it as independent generalization.

## Run

```bash
python -m affect_chat.evaluation \
  --manifest data/affect/manifest.csv \
  --image-root data/affect \
  --output-dir artifacts/affect-eval \
  --device auto
```

To compare a different classifier, repeat `--classifier-model` one or more
times. For example, `--classifier-model trpakov/vit-face-expression` runs only
that checkpoint. The default device preference is CUDA, Apple MPS, then CPU;
select `--device cpu`, `cuda`, or `mps` to override. Lower `--batch-size` if
memory is limited.

The frozen DINOv3 features are extracted from both splits, a balanced
multinomial logistic-regression probe is fit using **train only**, then all
models are evaluated on **test only**. Reports include accuracy,
balanced accuracy, macro/weighted F1, per-class precision/recall/F1, and
confusion matrices. JSON reports and CSV confusion matrices are written to the
output directory. Macro-F1 uses the labels observed in the test truth or model
predictions, so unexpected predicted classes are included rather than dropped.

## Interpretation and limitations

- Facial-expression datasets encode annotator labels, not ground truth about
  subjective affect. Report the task as expression classification.
- Report class support and per-class metrics; overall accuracy alone can hide
  imbalance and subgroup failures. Evaluate across relevant demographic and
  recording conditions where the data and consent allow it.
- The pipeline evaluates still face crops; it does not detect faces, process
  temporal dynamics, fuse speech, calibrate confidence, or establish real-world
  validity.
- Use consented data with documented provenance, retention, and access controls.
  Do not use these estimates for high-stakes decisions or diagnose users.
