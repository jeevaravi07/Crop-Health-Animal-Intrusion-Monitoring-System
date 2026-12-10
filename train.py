from __future__ import annotations
import argparse
import shutil
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

DATASET_ROOT = Path("dataset")

MODELS_CONFIG = {
    "leaf": {
        "dataset_dir": DATASET_ROOT / "leaf",
        "output_weights": Path("leaf_best.pt"),
        "run_name": "leaf_model_train",
    },
    "animal": {
        "dataset_dir": DATASET_ROOT / "animal",
        "output_weights": Path("animal_best.pt"),
        "run_name": "animal_model_train",
    },
}

BASE_MODEL = "yolo11n.pt"
EPOCHS = 50
BATCH_SIZE = 16
IMAGE_SIZE = 640

EXPECTED_ANIMALS = {"dog", "cat", "horse", "deer", "sheep", "elephant"}


def resolve_device() -> str | int:
    if torch.cuda.is_available():
        print(f"[INFO] Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        return 0
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[INFO] Using Apple MPS GPU")
        return "mps"
    print("[WARNING] No GPU detected. Training on CPU (this will be slower).")
    return "cpu"


def prepare_data_yaml(dataset_dir: Path, model_key: str) -> Path:
    """
    Validates data.yaml and rewrites paths to absolute paths so Ultralytics
    never fails on relative Roboflow paths (e.g., ../train/images).
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_dir.resolve()}\n"
            f"Expected YOLO dataset inside '{dataset_dir}'."
        )

    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Missing 'data.yaml' in {dataset_dir.resolve()}.\n"
            f"Export your dataset in YOLOv8/YOLOv11 format so data.yaml is included."
        )

    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    train_dir = dataset_dir / "train" / "images"
    val_dir = (
        dataset_dir / "valid" / "images"
        if (dataset_dir / "valid" / "images").exists()
        else dataset_dir / "val" / "images"
    )

    if not train_dir.exists():
        raise FileNotFoundError(f"Training images folder not found: {train_dir.resolve()}")
    if not val_dir.exists():
        print(f"[WARNING] Validation folder not found in {dataset_dir}. Using train folder for validation.")
        val_dir = train_dir

    names = data.get("names", [])
    class_list = list(names.values()) if isinstance(names, dict) else list(names)
    print(f"[INFO] '{model_key}' classes ({len(class_list)}): {class_list}")

    if model_key == "animal":
        lower_classes = {str(c).strip().lower() for c in class_list}
        matched = [
            c for c in lower_classes
            if any(target in c for target in EXPECTED_ANIMALS)
        ]
        if not matched:
            print(
                f"[WARNING] None of your animal classes {class_list} match "
                f"TARGET_ANIMALS {sorted(EXPECTED_ANIMALS)} in app.py!"
            )

    resolved_yaml = dataset_dir / "data_resolved.yaml"
    resolved_data = {
        "path": str(dataset_dir.resolve()),
        "train": str(train_dir.resolve()),
        "val": str(val_dir.resolve()),
        "nc": len(class_list),
        "names": class_list,
    }
    with open(resolved_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_data, f, sort_keys=False)

    return resolved_yaml


def train_single_model(model_key: str, epochs: int, batch: int, imgsz: int, device: str | int):
    cfg = MODELS_CONFIG[model_key]
    print("\n" + "=" * 60)
    print(f"  TRAINING {model_key.upper()} MODEL")
    print("=" * 60)

    resolved_yaml = prepare_data_yaml(cfg["dataset_dir"], model_key)

    model = YOLO(BASE_MODEL)
    results = model.train(
        data=str(resolved_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/detect",
        name=cfg["run_name"],
        exist_ok=True,
        patience=15,       
        save=True,
        plots=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        raise RuntimeError(f"Training finished, but {best_weights} was not generated.")

    shutil.copy2(best_weights, cfg["output_weights"])
    print(f"[SUCCESS] Copied trained weights -> {cfg['output_weights'].resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Leaf and Animal YOLO models")
    parser.add_argument(
        "--target",
        choices=["both", "leaf", "animal"],
        default="both",
        help="Which model to train (default: both)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE, help="Batch size (reduce to 8 if out of VRAM)")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE, help="Input image size")
    args = parser.parse_args()

    compute_device = resolve_device()

    targets = ["leaf", "animal"] if args.target == "both" else [args.target]
    for target in targets:
        train_single_model(
            model_key=target,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=compute_device,
        )

    print("\n[DONE] All requested models trained and saved. You can now run your Flask app.")