import os
import cv2
import numpy as np

# --------------------------------------------------
# Module 1: Data Preprocessing
# Project: Advanced Multi-Disease Detection
# --------------------------------------------------

# Input and output directories
INPUT_DIR = "dataset"
OUTPUT_DIR = "preprocessed_dataset"

# Image size required by the deep learning model
IMAGE_SIZE = (224, 224)


def preprocess_image(image_path):
    """
    Read and preprocess a single MRI/CT image.
    """

    # Read image in grayscale
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("Unable to read:", image_path)
        return None

    # Resize image
    image = cv2.resize(image, IMAGE_SIZE)

    # Noise reduction using Gaussian Blur
    image = cv2.GaussianBlur(image, (3, 3), 0)

    # Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    image = clahe.apply(image)

    # Normalize pixel values from 0-255 to 0-1
    image = image.astype(np.float32) / 255.0

    # Convert grayscale image to 3 channels
    image = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2RGB
    )

    return image


def process_dataset():
    """
    Process all images inside the dataset directory.
    """

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    processed_count = 0

    # Go through each class folder
    for class_name in os.listdir(INPUT_DIR):

        class_path = os.path.join(
            INPUT_DIR,
            class_name
        )

        # Skip files
        if not os.path.isdir(class_path):
            continue

        # Create corresponding output folder
        output_class_path = os.path.join(
            OUTPUT_DIR,
            class_name
        )

        os.makedirs(
            output_class_path,
            exist_ok=True
        )

        # Process every image
        for filename in os.listdir(class_path):

            image_path = os.path.join(
                class_path,
                filename
            )

            # Check image extension
            if filename.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
            ):

                image = preprocess_image(image_path)

                if image is not None:

                    # Convert normalized image back to
                    # 0-255 before saving
                    save_image = (
                        image * 255
                    ).astype(np.uint8)

                    output_path = os.path.join(
                        output_class_path,
                        filename
                    )

                    cv2.imwrite(
                        output_path,
                        save_image
                    )

                    processed_count += 1

                    print(
                        "Processed:",
                        filename
                    )

    print("\n--------------------------------")
    print("Preprocessing completed!")
    print("Total images:", processed_count)
    print("Output folder:", OUTPUT_DIR)
    print("--------------------------------")


# --------------------------------------------------
# Main Program
# --------------------------------------------------

if __name__ == "__main__":
    process_dataset()
