from pathlib import Path
from ultralytics import YOLO

from settings import (
    YOLO_MODELS,
    DEFAULT_LR,
    DEFAULT_BATCH,
    DEFAULT_EPOCHS,
    IMAGE_SIZE,
    DATASET,
    PROJECT,
    SEED
)


def train_model(
    yolo_model,
    run_label,
    lr=DEFAULT_LR,
    batch=DEFAULT_BATCH,
    epochs=DEFAULT_EPOCHS,
    seed=SEED
):

    model_name = Path(yolo_model).stem
    run_name = f"{model_name}_{run_label}"

    model = YOLO(yolo_model)

    model.train(
        data=DATASET,
        epochs=epochs,
        imgsz=IMAGE_SIZE,
        batch=batch,
        lr0=lr,
        optimizer="MuSGD",
        weight_decay=0.0005,
        dropout=0.0,
        patience=0,
        seed=seed,
        deterministic=True,
        project=str(PROJECT),
        name=run_name,
        exist_ok=True
    )

    return PROJECT / run_name / "weights" / "best.pt"


def train_models():

    trained_models = []

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem

        # Train with the default settings
        model_path = train_model(
            yolo_model=yolo_model,
            run_label="train"
        )

        trained_models.append({
            "model": model_name,
            "seed": SEED,
            "learning_rate": DEFAULT_LR,
            "epochs": DEFAULT_EPOCHS,
            "batch_size": DEFAULT_BATCH,
            "path": str(model_path)
        })

    return trained_models


def main():

    print("\n--- TRAINING: DEFAULT SETTINGS ---")

    train_models()

    print("\n--- TRAINING COMPLETED ---")


if __name__ == "__main__":
    main()