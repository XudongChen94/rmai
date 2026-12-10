from ultralytics import YOLO
from pathlib import Path
import csv


YOLO_MODELS = [
    "yolov8n-cls.pt",
    "yolo11n-cls.pt",
    "yolo26n-cls.pt"
]

LEARNING_RATES = [0.01, 0.001, 0.0001]
IMAGE_SIZES = [224, 320]
BATCH_SIZES = [8, 16, 32]

DATASET = "data/yolo_dataset"
PROJECT = "runs/classify"

EPOCHS = 100
SEED = 42


def train_model(yolo_model, lr, imgsz, batch, experiment):

    model_name = Path(yolo_model).stem

    run_name = f"{model_name}_{experiment}"

    model = YOLO(yolo_model)

    model.train(
        data=DATASET,
        epochs=EPOCHS,
        imgsz=imgsz,
        batch=batch,
        lr0=lr,
        optimizer="AdamW",
        weight_decay=0.0005,
        dropout=0.0,
        patience=0,
        seed=SEED,
        deterministic=True,
        project=PROJECT,
        name=run_name,
        exist_ok=True
    )

    return Path(PROJECT) / run_name / "weights" / "best.pt"


def validate_model(model_path, imgsz):

    model = YOLO(str(model_path))

    metrics = model.val(
        data=DATASET,
        split="val",
        imgsz=imgsz
    )

    return metrics.top1


def save_results(results):

    output = Path(PROJECT) / "experiment_results.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "experiment",
                "learning_rate",
                "image_size",
                "batch_size",
                "accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(results)


def experiment_learning_rate():

    results = []
    best_settings = {}

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem
        best_accuracy = -1

        # Train the models with different learning rates
        for lr in LEARNING_RATES:

            model_path = train_model(
                yolo_model=yolo_model,
                lr=lr,
                imgsz=224,
                batch=16,
                experiment=f"lr_{lr}"
            )

            # Validate the model to measure the results
            accuracy = validate_model(model_path, 224)

            results.append({
                "model": model_name,
                "experiment": "learning_rate",
                "learning_rate": lr,
                "image_size": 224,
                "batch_size": 16,
                "accuracy": accuracy
            })

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_settings[model_name] = {
                    "lr": lr,
                    "imgsz": 224,
                    "batch": 16
                }

    return results, best_settings


def experiment_image_size(best_settings):

    results = []

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem
        lr = best_settings[model_name]["lr"]

        best_accuracy = -1

        # Train the models with different image sizes
        for imgsz in IMAGE_SIZES:

            model_path = train_model(
                yolo_model=yolo_model,
                lr=lr,
                imgsz=imgsz,
                batch=16,
                experiment=f"imgsz_{imgsz}"
            )

            # Validate the model to measure the results
            accuracy = validate_model(model_path, imgsz)

            results.append({
                "model": model_name,
                "experiment": "image_size",
                "learning_rate": lr,
                "image_size": imgsz,
                "batch_size": 16,
                "accuracy": accuracy
            })

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_settings[model_name]["imgsz"] = imgsz

    return results, best_settings


def experiment_batch_size(best_settings):

    results = []

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem

        lr = best_settings[model_name]["lr"]
        imgsz = best_settings[model_name]["imgsz"]

        # Train the models with different batch sizes
        for batch in BATCH_SIZES:

            model_path = train_model(
                yolo_model=yolo_model,
                lr=lr,
                imgsz=imgsz,
                batch=batch,
                experiment=f"batch_{batch}"
            )
            
            # Validate the model to measure the results
            accuracy = validate_model(model_path, imgsz)

            results.append({
                "model": model_name,
                "experiment": "batch_size",
                "learning_rate": lr,
                "image_size": imgsz,
                "batch_size": batch,
                "accuracy": accuracy
            })

    return results


def main():

    all_results = []

    print("\n--- EXPERIMENT 1: LEARNING RATE ---")

    results_lr, best_settings = experiment_learning_rate()
    all_results.extend(results_lr)

    print("\n--- EXPERIMENT 2: IMAGE SIZE ---")

    results_imgsz, best_settings = experiment_image_size(
        best_settings
    )
    all_results.extend(results_imgsz)

    print("\n--- EXPERIMENT 3: BATCH SIZE ---")

    results_batch = experiment_batch_size(best_settings)
    all_results.extend(results_batch)

    save_results(all_results)

    print("\n--- EXPERIMENTS COMPLETED ---")
    print("Results saved to experiment_results.csv")


if __name__ == "__main__":
    main()