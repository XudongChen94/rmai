import os
import shutil
from getpass import getpass
import kagglehub
from pathlib import Path
from sklearn.model_selection import train_test_split


def data_ophalen():
    """
    Haalt alle data op en slaat deze op in python project omgeving.Hier heb je enkel een Kaggle API nodig.
    Deze kan je ophalen als je een account aanmaakt in Kaggle en een API aanmaakt.
    :return:
    """
    #Kaggle API authenticatie
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    token_file = kaggle_dir / "access_token"

    if not token_file.exists():
        token = getpass("Voer je Kaggle API-token in: ").strip()

        if not token.startswith("KGAT_"):
            raise ValueError("Ongeldige Kaggle API-token.")

        token_file.write_text(token)
        os.chmod(token_file, 0o600)

    #Dataset instellingen
    dataset = "unaissait/curated-chest-xray-image-dataset-for-covid19"

    project_folder = Path(__file__).resolve().parent
    data_folder = project_folder / "data"

    # Alleen deze map wordt in je project opgeslagen
    output_folder = data_folder / "covid_normal_only"

    selected_classes = ["COVID-19", "Normal"]

    data_folder.mkdir(parents=True, exist_ok=True)

    #Controleer of beide klassen al aanwezig zijn
    def dataset_is_complete():

        if not output_folder.exists():
            return False

        for class_name in selected_classes:
            class_folder = output_folder / class_name

            if not class_folder.exists():
                return False

            images = [
                f for f in class_folder.rglob("*")
                if f.is_file()
                and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ]

            if not images:
                return False

        return True

    if dataset_is_complete():
        print("Dataset is al aanwezig. Download wordt overgeslagen.")

    else:
        print("Dataset wordt opgehaald via Kaggle...")

        # KaggleHub downloadt naar zijn eigen cache
        downloaded_path = Path(
            kagglehub.dataset_download(dataset)
        )

        print("Download voltooid!")

        # Zoek de juiste klassen in de download
        class_folders = {}

        for folder in downloaded_path.rglob("*"):
            if folder.is_dir():
                name = folder.name.strip().lower()

                if name in {"covid-19", "normal"}:
                    class_folders[name] = folder

        for class_name in selected_classes:
            if class_name.lower() not in class_folders:
                raise FileNotFoundError(
                    f"Map {class_name} niet gevonden in Kaggle-download."
                )

        # Kopieer alleen de gewenste klassen
        # Verwijder eventueel een onvolledige eerdere selectie
        if output_folder.exists():
            shutil.rmtree(output_folder)

        output_folder.mkdir(parents=True)

        for class_name in selected_classes:

            source = class_folders[class_name.lower()]
            destination = output_folder / class_name

            shutil.copytree(source, destination)

            print(f"{class_name} gekopieerd!")

   # Controleer het resultaat
    print("\nResultaat:")

    for class_name in selected_classes:

        folder = output_folder / class_name

        images = [
            f for f in folder.rglob("*")
            if f.is_file()
            and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        print(f"{class_name}: {len(images)} afbeeldingen")

    print("\nDataset klaar!")
    print("Locatie:", output_folder)

    return output_folder

def split_data(source_folder):
    """
    Data splitten in train, test en validation. Hier is het beste om gebruik te maken van 70/15/15.
    Omdat de data  niet gelijk is word er gebruik gemaakt van stratified splitting, zodat de training data niet bijv
    enkel uit covid afbeeldingen bestaat. Hier word gebruikt van random state van 42, zorgt er voor dat je dezelfde
    verdeling behoudt (standaard)
    :return:
    """

    #Bronmap en bestemmingsmap
    source_folder = Path(source_folder)

    project_folder = Path(__file__).resolve().parent
    split_folder = project_folder / "data" / "yolo_dataset"

    print("Bronmap:", source_folder)
    print("Bestemmingsmap:", split_folder)

    print("\nWe beginnen met het splitten van de data (70/15/15).")

    classes = ["COVID-19", "Normal"]
    image_extensions = {".jpg", ".jpeg", ".png"}

    # Verzamel afbeeldingen en labels
    image_paths = []
    labels = []

    for class_name in classes:

        class_folder = source_folder / class_name

        if not class_folder.exists():
            raise FileNotFoundError(
                f"Map niet gevonden: {class_folder}"
            )

        images = [
            file for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in image_extensions
        ]

        image_paths.extend(images)
        labels.extend([class_name] * len(images))

        print(f"{class_name}: {len(images)} afbeeldingen gevonden")

    #Controleer of beide klassen voldoende afbeeldingen hebben
    for class_name in classes:
        if labels.count(class_name) < 2:
            raise ValueError(
                f"Te weinig afbeeldingen voor {class_name}"
            )

    if len(image_paths) == 0:
        raise ValueError("Geen afbeeldingen gevonden.")

    #Controleer of de dataset al gesplitst is
    if split_folder.exists() and any(split_folder.iterdir()):
        raise FileExistsError(
            "Dataset is al gesplitst. "
            "Verwijder yolo_dataset als je opnieuw wilt splitten."
        )

    #Eerste verdeling: 70% training, 30% tijdelijk
    X_train, X_temp, y_train, y_temp = train_test_split(
        image_paths, #locatie van de afbeeldingen
        labels, #klasse
        test_size=0.30,
        random_state=42, #vaste waarde
        stratify=labels #zo blijft verhouding tussen klassen hetzelfde
    )

    #Tweede verdeling: 15% validation, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    #Maak mappen en kopieer afbeeldingen naar de correcte map, zodat je data goed gesplit is
    splits = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test)
    }

    for split_name, (images, image_labels) in splits.items():

        for image, label in zip(images, image_labels):

            destination_folder = split_folder / split_name / label

            destination_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(
                image,
                destination_folder / image.name
            )

    #resultaten
    print("\n--- DATA SPLITTING RESULTATEN ---")

    total_images = 0

    for split_name, (images, image_labels) in splits.items():
        count = len(images)
        total_images += count
        percentage = (count / len(image_paths)) * 100

        print(f"\n{split_name.upper()}:")
        print(f"Totaal aantal afbeeldingen: {count}")
        print(f"Percentage: {percentage:.2f}%")

        for class_name in classes:
            class_count = image_labels.count(class_name)
            print(f"{class_name}: {class_count}")

    print("\n------------------------------")
    print(f"TOTAAL: {total_images} afbeeldingen")
    print("------------------------------")

    print("\nDataset succesvol verdeeld!")
    print("Opgeslagen in:", split_folder)


def main():
    output_folder= data_ophalen()
    split_data(output_folder)


main()