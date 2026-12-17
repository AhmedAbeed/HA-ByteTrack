"""Generate Google Colab GPU notebook for fine-tuning an all-around YOLO detector -> ONNX."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "train_custom_detector_colab.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb["metadata"]["colab"] = {
        "name": "HA_ByteTrack_Train_Detector_Colab.ipynb",
        "provenance": [],
        "gpuType": "T4",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            """# Train / Fine-Tune an All-Around ONNX Detector for HA-ByteTrack (Google Colab GPU)

Use this free GPU notebook to **export or fine-tune a modern YOLO11 / YOLOv8 detector** (47%+ COCO mAP, or fine-tuned on **CrowdHuman / MOT17 / custom objects**) and drop the resulting `.onnx` file straight into **HA-ByteTrack Studio** (`data/real_demo/`).

`HA-ByteTrack Studio` automatically detects both **YOLOX** (`[1, N, 85]`) and **YOLOv8 / YOLO11** (`[1, 84, 8400]`) ONNX models!"""
        ),
        nbf.v4.new_code_cell(
            """# 1. Check GPU & Install Ultralytics + ONNX Export Tools
!nvidia-smi
!pip install -q ultralytics onnx onnxslim onnxruntime"""
        ),
        nbf.v4.new_markdown_cell(
            """## Option A (Fastest — 1 Minute): Export Pretrained Modern `YOLO11s` / `YOLO11n` to ONNX
`YOLO11s` achieves **47.0% COCO mAP** (far stronger all-around generalization than 2021 YOLOX-Nano's 25.8% mAP) and drops directly into `HA-ByteTrack Studio`."""
        ),
        nbf.v4.new_code_cell(
            """from ultralytics import YOLO

# Choose 'yolo11n.pt' (ultra-fast, 39.5 mAP) or 'yolo11s.pt' (47.0 mAP, recommended all-around)
model = YOLO("yolo11s.pt")
onnx_path = model.export(format="onnx", imgsz=640, simplify=True, opset=12)
print("Exported ONNX ready for HA-ByteTrack Studio:", onnx_path)

# Download to your PC and place inside Master/data/real_demo/
# from google.colab import files
# files.download(onnx_path)"""
        ),
        nbf.v4.new_markdown_cell(
            """## Option B: Fine-Tune on Custom / Multi-Domain Tracking Dataset (VisDrone, CrowdHuman, or Custom Roboflow Dataset)
Point `DATA_YAML` to any YOLO-format dataset (`VisDrone.yaml`, `coco128.yaml`, or your custom dataset with dolls/people/vehicles), train on T4 GPU, and export to `.onnx`."""
        ),
        nbf.v4.new_code_cell(
            """from ultralytics import YOLO

DATA_YAML = "VisDrone.yaml"  # Or path to your custom dataset.yaml (e.g., CrowdHuman / custom objects)
EPOCHS = 30
IMGSZ = 640

model = YOLO("yolo11s.pt")
results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=16,
    device=0,
    mosaic=1.0,
    mixup=0.15,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    project="ha_bytetrack_detector",
    name="finetuned_all_around",
)

best_model = YOLO("ha_bytetrack_detector/finetuned_all_around/weights/best.pt")
exported_onnx = best_model.export(format="onnx", imgsz=IMGSZ, simplify=True, opset=12)
print("Fine-tuned ONNX exported to:", exported_onnx)"""
        ),
    ]

    nb["cells"] = cells
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote GPU training notebook -> {NB_PATH}")


if __name__ == "__main__":
    main()
