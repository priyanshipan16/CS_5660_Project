
from pathlib import Path
import json
import shutil

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent

SOURCE_DIR = PROJECT_DIR / "data"
TARGET_DIR = PROJECT_DIR / "data_v1_1"


def setup_assets():

    if TARGET_DIR.exists():

        raise FileExistsError(
            "Target already exists. No files were overwritten."
        )

    original_records = json.loads(
        (SOURCE_DIR / "extracted_shapes.json").read_text()
    )

    additional_records = json.loads(
        (PACKAGE_DIR / "metadata"
         / "additional_shapes.json").read_text()
    )

    original_ids = {
        record["id"] for record in original_records
    }

    additional_ids = {
        record["id"] for record in additional_records
    }

    assert not original_ids.intersection(additional_ids)
    assert len(additional_ids) == len(additional_records)

    # Validate source files before copying.
    for record in additional_records:

        assert (
            SOURCE_DIR / record["original_file"]
        ).is_file()

        assert (
            PACKAGE_DIR / "masks"
            / f"{record['id']}.png"
        ).is_file()

        assert (
            PACKAGE_DIR / "cutouts"
            / f"{record['id']}.png"
        ).is_file()

        for field in ["mask_file", "cutout_file"]:

            assert not (
                SOURCE_DIR / record[field]
            ).exists()

    for path in (PACKAGE_DIR / "kits").glob("*.json"):

        assert not (
            SOURCE_DIR / "kits" / path.name
        ).exists()

    # Copy original assets without modifying them.
    shutil.copytree(SOURCE_DIR, TARGET_DIR)

    for record in additional_records:

        image_id = record["id"]

        shutil.copy2(
            PACKAGE_DIR / "masks" / f"{image_id}.png",
            TARGET_DIR / record["mask_file"]
        )

        shutil.copy2(
            PACKAGE_DIR / "cutouts" / f"{image_id}.png",
            TARGET_DIR / record["cutout_file"]
        )

    combined = original_records + additional_records

    for record in combined:

        for field in [
            "original_file", "mask_file", "cutout_file"
        ]:

            assert (TARGET_DIR / record[field]).is_file()

    (TARGET_DIR / "extracted_shapes.json").write_text(
        json.dumps(combined, indent=4, allow_nan=False)
    )

    shutil.copy2(
        PACKAGE_DIR / "metadata" / "real_metadata_30.csv",
        TARGET_DIR / "real_metadata.csv"
    )

    for path in (PACKAGE_DIR / "kits").glob("*.json"):

        shutil.copy2(
            path,
            TARGET_DIR / "kits" / path.name
        )

    print("Optional asset directory created:", TARGET_DIR)
    print("Total shape records:", len(combined))
    print("Original data directory unchanged")


if __name__ == "__main__":
    setup_assets()
