"""
TerraSpectra - Dataset Inspector

Purpose:
Inspect raw agricultural and hyperspectral datasets
before preprocessing and model training.
"""

import os
from datetime import datetime


# Supported dataset file formats
SUPPORTED_FORMATS = {
    ".tif": "TIFF Image",
    ".tiff": "TIFF Image",
    ".hdr": "ENVI Header",
    ".img": "ENVI Image",
    ".npy": "NumPy Array",
    ".npz": "Compressed NumPy Array",
    ".csv": "CSV Data",
    ".json": "JSON Data",
    ".jpg": "JPEG Image",
    ".jpeg": "JPEG Image",
    ".png": "PNG Image"
}


def get_file_size(file_path):
    """Return file size in MB."""

    size_bytes = os.path.getsize(file_path)

    return round(size_bytes / (1024 * 1024), 2)


def inspect_dataset(dataset_path):
    """
    Inspect all files inside a dataset directory.

    Returns information about files, formats and storage.
    """

    if not os.path.exists(dataset_path):
        print("Dataset folder does not exist.")
        return None

    if not os.path.isdir(dataset_path):
        print("Provided path is not a directory.")
        return None

    report = {
        "dataset_path": dataset_path,
        "inspection_date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "total_files": 0,
        "total_folders": 0,
        "total_size_mb": 0,
        "supported_files": [],
        "unsupported_files": []
    }

    for root, directories, files in os.walk(dataset_path):

        report["total_folders"] += len(directories)

        for file_name in files:

            file_path = os.path.join(root, file_name)

            extension = os.path.splitext(file_name)[1].lower()

            try:
                size = get_file_size(file_path)
            except OSError:
                continue

            report["total_files"] += 1
            report["total_size_mb"] += size

            file_info = {
                "name": file_name,
                "path": file_path,
                "format": extension,
                "size_mb": size
            }

            if extension in SUPPORTED_FORMATS:
                file_info["description"] = SUPPORTED_FORMATS[extension]

                report["supported_files"].append(file_info)

            else:
                report["unsupported_files"].append(file_info)

    report["total_size_mb"] = round(
        report["total_size_mb"], 2
    )

    return report


def display_report(report):
    """Display dataset inspection results."""

    if report is None:
        return

    print("\n========== TERRASPECTRA DATASET REPORT ==========")

    print("Dataset Path:", report["dataset_path"])

    print("Inspection Date:", report["inspection_date"])

    print("Total Files:", report["total_files"])

    print("Total Folders:", report["total_folders"])

    print("Total Storage:", report["total_size_mb"], "MB")

    print("\n---------- SUPPORTED FILES ----------")

    if report["supported_files"]:

        for file in report["supported_files"]:

            print(
                file["name"],
                "|",
                file["description"],
                "|",
                file["size_mb"],
                "MB"
            )

    else:
        print("No supported files found.")

    print("\n---------- UNSUPPORTED FILES ----------")

    if report["unsupported_files"]:

        for file in report["unsupported_files"]:

            print(
                file["name"],
                "|",
                file["format"],
                "|",
                file["size_mb"],
                "MB"
            )

    else:
        print("No unsupported files found.")

    print("\n---------- DATASET STATUS ----------")

    if report["total_files"] == 0:

        print("Dataset folder is empty.")

    elif report["supported_files"]:

        print("Dataset files detected.")

        print("Ready for detailed format inspection.")

    else:

        print("Files exist, but no supported formats were detected.")

    print("=================================================\n")


def save_report(report, output_path):
    """Save the inspection report as a text file."""

    if report is None:
        return

    with open(output_path, "w", encoding="utf-8") as file:

        file.write("TERRASPECTRA DATASET INSPECTION REPORT\n")

        file.write("--------------------------------------\n")

        file.write(
            "Dataset Path: "
            + report["dataset_path"]
            + "\n"
        )

        file.write(
            "Total Files: "
            + str(report["total_files"])
            + "\n"
        )

        file.write(
            "Total Folders: "
            + str(report["total_folders"])
            + "\n"
        )

        file.write(
            "Total Storage: "
            + str(report["total_size_mb"])
            + " MB\n"
        )

        file.write("\nSUPPORTED FILES:\n")

        for item in report["supported_files"]:

            file.write(
                item["name"]
                + " - "
                + item["description"]
                + " - "
                + str(item["size_mb"])
                + " MB\n"
            )

        file.write("\nUNSUPPORTED FILES:\n")

        for item in report["unsupported_files"]:

            file.write(
                item["name"]
                + " - "
                + item["format"]
                + "\n"
            )

    print("Inspection report saved:", output_path)


if __name__ == "__main__":

    # Our raw dataset folder
    dataset_folder = os.path.join(
        "data",
        "raw"
    )

    # Inspect the dataset
    dataset_report = inspect_dataset(dataset_folder)

    # Display the results
    display_report(dataset_report)

    # Save the report
    if dataset_report is not None:

        save_report(
            dataset_report,
            os.path.join(
                "data",
                "dataset_inspection_report.txt"
            )
        )