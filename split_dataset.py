import os
import shutil
import random

SOURCE_DIR = "Frames"
TRAIN_DIR = "processed_data"

SPLIT_RATIO = {
    "train": 0.7,
    "validation": 0.15,
    "test": 0.15
}

CLASSE = ["real", "fake"]


def create_folders():

    
    if os.path.exists(TRAIN_DIR):
        shutil.rmtree(TRAIN_DIR)

    for split in SPLIT_RATIO:
        for cls in CLASSE:
            path = os.path.join(TRAIN_DIR, split, cls)
            os.makedirs(path, exist_ok=True)


def split_images():

    for cls in CLASSE:

        source_class_path = os.path.join(SOURCE_DIR, cls)
        all_images = []

        for root, _, files in os.walk(source_class_path):
            for file in files:
                if file.endswith(".jpg"):
                    all_images.append(os.path.join(root, file))

        random.shuffle(all_images)

        total_images = len(all_images)

        nbre_train_end = int(total_images * SPLIT_RATIO["train"])
        nbre_validation_end = nbre_train_end + int(total_images * SPLIT_RATIO["validation"])

        train_images = all_images[:nbre_train_end]
        validation_images = all_images[nbre_train_end:nbre_validation_end]
        test_images = all_images[nbre_validation_end:]

        for img_list, split in zip(
            [train_images, validation_images, test_images],
            ["train", "validation", "test"]
        ):
            for img_path in img_list:
                filename = os.path.basename(img_path)
                destination_path = os.path.join(TRAIN_DIR, split, cls, filename)
                shutil.copy(img_path, destination_path)

        print(f"{cls} : {len(all_images)} images réparties")


def main():
    create_folders()
    split_images()
    print("Split terminé !")


if __name__ == "__main__":
    main()
