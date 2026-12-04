# YOLO Computer Vision Assignment (Four Practical Tasks)

**Student:** Kareem Khaled  
**Course:** Route Academy — Computer Vision / YOLO Assignment  

This repository contains the four completed Ultralytics YOLO Jupyter notebooks, training metrics & charts, saved model weights (`best.pt`, `last.pt`), and annotated prediction outputs for all four subtasks.

---

## Repository Structure

```text
yolo-computer-vision-assignment/
├── README.md
├── notebooks/
│   ├── kareem_khaled_fire_smoke_detection.ipynb
│   ├── kareem_khaled_object_counting.ipynb
│   ├── kareem_khaled_visioneye_mapping.ipynb
│   └── kareem_khaled_neural_ocean_detection.ipynb
└── outputs/
    ├── subtask1_fire_smoke/        # best.pt, last.pt, results.png, confusion_matrix.png, fire_smoke_prediction.mp4
    ├── subtask2_object_counting/   # counting_line_preview.png, object_counting_samples.png, object_counting_output.mp4
    ├── subtask3_visioneye/         # visioneye_samples.png, visioneye_output.mp4
    └── subtask4_neural_ocean/      # best.pt, last.pt, results.png, confusion_matrix.png, unseen_test_grid.png, test_predictions/
```

---

## Subtasks Overview

| Subtask | Topic | Notebook | Model & Key Parameters |
|---|---|---|---|
| **Subtask 1** | Fire & Smoke Detection | [kareem_khaled_fire_smoke_detection.ipynb](notebooks/kareem_khaled_fire_smoke_detection.ipynb) | Custom `yolo11n.pt` trained on Roboflow Fire & Smoke v14 (`imgsz=640`, `50 epochs`) |
| **Subtask 2** | Object Counting in Video | [kareem_khaled_object_counting.ipynb](notebooks/kareem_khaled_object_counting.ipynb) | Pretrained `yolo11n.pt` + `solutions.ObjectCounter` across defined highway line `(100, 450) -> (1180, 450)` |
| **Subtask 3** | VisionEye Object Mapping | [kareem_khaled_visioneye_mapping.ipynb](notebooks/kareem_khaled_visioneye_mapping.ipynb) | Pretrained `yolo11n.pt` + `solutions.VisionEye` filtered for `person` & `car` |
| **Subtask 4** | Neural Ocean Custom Detection | [kareem_khaled_neural_ocean_detection.ipynb](notebooks/kareem_khaled_neural_ocean_detection.ipynb) | Custom `yolo11n.pt` trained on Roboflow Neural Ocean v3 (`15 classes`, `imgsz=832`, `SGD`, `lr0=0.005`, `patience=10`, `60 epochs`) |

---

## Observed Validation Results (Best Weights)

- **Subtask 1 (`Fire & Smoke v14`):** Precision `0.6603` | Recall `0.5378` | mAP@50 `0.5843` | mAP@50-95 `0.2796`
- **Subtask 4 (`Neural Ocean v3`):** Precision `0.7716` | Recall `0.7509` | mAP@50 `0.7882` (peak `0.7922`) | mAP@50-95 `0.5007`

---

## Notes on Reproducibility & Security
- Roboflow datasets are downloaded programmatically using `ROBOFLOW_API_KEY` from **Google Colab Secrets** (`google.colab.userdata`) or environment variables — no API keys are hardcoded in the notebooks.
- All four notebooks include step-by-step Markdown explanations, answers to all assignment questions, inline visualizations, and final observations/limitations.
