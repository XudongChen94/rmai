from pathlib import Path
import csv
import json



YOLO_MODELS = [
    "yolov8n-cls.pt",
    "yolo11n-cls.pt",
    "yolo26n-cls.pt"
]


# Default training settings
DEFAULT_LR = 0.001
DEFAULT_BATCH = 16
DEFAULT_EPOCHS = 50
IMAGE_SIZE = 224


# Values tested in the validation experiments
LEARNING_RATES = [0.01, 0.001, 0.0001]
EPOCHS_LIST = [25, 50, 100]
BATCH_SIZES = [8, 16, 32]


DATASET = "data/yolo_dataset"
PROJECT = Path("runs/classify")


SEED = 42                       # Used for validation experiments
SEEDS = [42, 43, 44, 45, 46]    # Used for final training and testing


# Output files
VAL_RESULTS_FILE = PROJECT / "validation_results.csv"
TEST_RESULTS_FILE = PROJECT / "test_results.csv"
BEST_SETTINGS_FILE = PROJECT / "best_settings.json"
FINAL_MODELS_FILE = PROJECT / "final_models.json"


VAL_FIELDNAMES = [
    "model",
    "experiment",
    "seed",
    "learning_rate",
    "epochs",
    "batch_size",
    "accuracy"
]

TEST_FIELDNAMES = [
    "model",
    "seed",
    "learning_rate",
    "epochs",
    "batch_size",
    "accuracy",
    "precision",
    "recall",
    "f1"
]



def save_result(row, output, fieldnames):

    # Append each result directly, so nothing is lost if the script crashes
    output.parent.mkdir(parents=True, exist_ok=True)
    new_file = not output.exists()

    with open(output, "a", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        if new_file:
            writer.writeheader()

        writer.writerow(row)



def save_json(data, output):

    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w") as file:
        json.dump(data, file, indent=2)



def load_json(path):

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the previous step first.")

    with open(path) as file:
        return json.load(file)