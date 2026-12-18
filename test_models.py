from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from settings import (
    IMAGE_SIZE,
    DATASET,
    TEST_RESULTS_FILE,
    TEST_FIELDNAMES,
    FINAL_MODELS_FILE,
    save_result,
    load_json
)



def test_model(model_path):

    model = YOLO(str(model_path))

    # Map folder name (e.g. "PNEUMONIA") to the class index of the model
    name_to_idx = {name: idx for idx, name in model.names.items()}
    test_dir = Path(DATASET) / "test"

    y_true, y_pred = [], []

    for class_dir in sorted(test_dir.iterdir()):

        if not class_dir.is_dir():
            continue

        true_idx = name_to_idx[class_dir.name]

        # Predict every image in this class folder
        for result in model.predict(
            source=str(class_dir),
            imgsz=IMAGE_SIZE,
            stream=True,
            verbose=False
        ):
            y_true.append(true_idx)
            y_pred.append(int(result.probs.top1))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }



def test_models(trained_models):

    results = []

    for trained_model in trained_models:

        # Evaluate on the held-out test set
        test_metrics = test_model(trained_model["path"])

        row = {
            "model": trained_model["model"],
            "seed": trained_model["seed"],
            "learning_rate": trained_model["learning_rate"],
            "epochs": trained_model["epochs"],
            "batch_size": trained_model["batch_size"],
            **test_metrics
        }
        results.append(row)
        save_result(row, TEST_RESULTS_FILE, TEST_FIELDNAMES)

    return results



def main():

    trained_models = load_json(FINAL_MODELS_FILE)

    # Start with an empty test results file
    if TEST_RESULTS_FILE.exists():
        TEST_RESULTS_FILE.unlink()

    print("\n--- TESTING: TEST SET ---")

    test_models(trained_models)

    print("\n--- TESTING COMPLETED ---")
    print(f"Results saved to {TEST_RESULTS_FILE}")



if __name__ == "__main__":
    main()