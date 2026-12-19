from pathlib import Path
from ultralytics import YOLO

from train_models import train_model
from settings import (
    YOLO_MODELS,
    DEFAULT_BATCH,
    DEFAULT_EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATES,
    EPOCHS_LIST,
    BATCH_SIZES,
    DATASET,
    SEED,
    VAL_RESULTS_FILE,
    VAL_FIELDNAMES,
    FINAL_MODELS_FILE,
    save_result,
    save_json
)


# Stores validation results of configurations that were already trained
_cache = {}


def validate_model(model_path):

    model = YOLO(str(model_path))

    metrics = model.val(
        data=DATASET,
        split="val",
        imgsz=IMAGE_SIZE
    )

    return float(metrics.top1)


def train_and_validate(yolo_model, lr, batch, epochs):

    key = (yolo_model, lr, batch, epochs)

    if key not in _cache:

        unique_label = f"lr_{lr}_epochs_{epochs}_batch_{batch}"

        model_path = train_model(
            yolo_model=yolo_model,
            run_label=unique_label,
            lr=lr,
            batch=batch,
            epochs=epochs
        )

        accuracy = validate_model(model_path)

        _cache[key] = {
            "accuracy": accuracy,
            "path": str(model_path)
        }

    return _cache[key]


def experiment_learning_rate():

    results = []
    best_settings = {}

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem
        best_accuracy = -1

        # Train the models with different learning rates
        for lr in LEARNING_RATES:

            result = train_and_validate(
                yolo_model=yolo_model,
                lr=lr,
                batch=DEFAULT_BATCH,
                epochs=DEFAULT_EPOCHS
            )

            accuracy = result["accuracy"]

            row = {
                "model": model_name,
                "run_label": f"experiment_lr_{lr}",
                "seed": SEED,
                "learning_rate": lr,
                "epochs": DEFAULT_EPOCHS,
                "batch_size": DEFAULT_BATCH,
                "accuracy": accuracy
            }

            results.append(row)
            save_result(row, VAL_RESULTS_FILE, VAL_FIELDNAMES)

            if accuracy > best_accuracy:

                best_accuracy = accuracy

                best_settings[model_name] = {
                    "lr": lr,
                    "epochs": DEFAULT_EPOCHS,
                    "batch": DEFAULT_BATCH,
                    "accuracy": accuracy,
                    "path": result["path"]
                }

    return results, best_settings


def experiment_epochs(best_settings):

    results = []

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem
        lr = best_settings[model_name]["lr"]

        best_accuracy = -1

        # Train the models with different numbers of epochs
        for epochs in EPOCHS_LIST:

            result = train_and_validate(
                yolo_model=yolo_model,
                lr=lr,
                batch=DEFAULT_BATCH,
                epochs=epochs
            )

            accuracy = result["accuracy"]

            row = {
                "model": model_name,
                "run_label": f"experiment_epochs_{epochs}",
                "seed": SEED,
                "learning_rate": lr,
                "epochs": epochs,
                "batch_size": DEFAULT_BATCH,
                "accuracy": accuracy
            }

            results.append(row)
            save_result(row, VAL_RESULTS_FILE, VAL_FIELDNAMES)

            if accuracy > best_accuracy:

                best_accuracy = accuracy

                best_settings[model_name].update({
                    "epochs": epochs,
                    "batch": DEFAULT_BATCH,
                    "accuracy": accuracy,
                    "path": result["path"]
                })

    return results, best_settings


def experiment_batch_size(best_settings):

    results = []

    for yolo_model in YOLO_MODELS:

        model_name = Path(yolo_model).stem

        lr = best_settings[model_name]["lr"]
        epochs = best_settings[model_name]["epochs"]

        best_accuracy = -1

        # Train the models with different batch sizes
        for batch in BATCH_SIZES:

            result = train_and_validate(
                yolo_model=yolo_model,
                lr=lr,
                batch=batch,
                epochs=epochs
            )

            accuracy = result["accuracy"]

            row = {
                "model": model_name,
                "run_label": f"experiment_batch_{batch}",
                "seed": SEED,
                "learning_rate": lr,
                "epochs": epochs,
                "batch_size": batch,
                "accuracy": accuracy
            }

            results.append(row)
            save_result(row, VAL_RESULTS_FILE, VAL_FIELDNAMES)

            if accuracy > best_accuracy:

                best_accuracy = accuracy

                best_settings[model_name].update({
                    "batch": batch,
                    "accuracy": accuracy,
                    "path": result["path"]
                })

    return results, best_settings


def main():

    # Start with an empty validation results file
    if VAL_RESULTS_FILE.exists():
        VAL_RESULTS_FILE.unlink()

    print("\n--- VALIDATION 1: LEARNING RATE ---")

    _, best_settings = experiment_learning_rate()
    save_json(best_settings, FINAL_MODELS_FILE)

    print("\n--- VALIDATION 2: EPOCHS ---")

    _, best_settings = experiment_epochs(best_settings)
    save_json(best_settings, FINAL_MODELS_FILE)

    print("\n--- VALIDATION 3: BATCH SIZE ---")

    _, best_settings = experiment_batch_size(best_settings)
    save_json(best_settings, FINAL_MODELS_FILE)

    print("\n--- VALIDATION COMPLETED ---")
    print(f"Results saved to {VAL_RESULTS_FILE}")
    print(f"Final models saved to {FINAL_MODELS_FILE}")


if __name__ == "__main__":
    main()