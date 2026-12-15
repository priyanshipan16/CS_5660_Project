
from pathlib import Path
import argparse

import cv2
import pandas as pd

from extraction_v1_1 import (
    extract_shape_v1_1,
    extract_shape_properties
)

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent


def evaluate():

    metadata = pd.read_csv(
        PACKAGE_DIR / "metadata" / "real_metadata_30.csv"
    )

    reference = pd.read_csv(
        PACKAGE_DIR / "reports" / "version_1_1"
        / "real_final.csv"
    )

    lookup = metadata.set_index("image_id")

    cv2.setRNGSeed(42)

    records = []

    # Preserve the validated processing order
    for image_id in reference["image_id"]:

        row = lookup.loc[image_id]

        record = {
            "image_id": image_id,
            "expected_shape": row["expected_shape"],
            "predicted_shape": "unknown",
            "extraction_success": False,
            "correct": False,
            "method": "failed",
            "vertices": None,
            "circularity": None,
            "aspect_ratio": None,
            "error": None
        }

        try:

            result = extract_shape_v1_1(
                str(PROJECT_DIR / row["image_path"])
            )

            if result is not None:

                properties = extract_shape_properties(
                    result["rgb"],
                    result["mask"],
                    result["contour"]
                )

                prediction = properties["predicted_type"]

                record.update({
                    "predicted_shape": prediction,
                    "extraction_success": True,
                    "correct": prediction == row["expected_shape"],
                    "method": result["method"],
                    "vertices": properties["vertices"],
                    "circularity": properties["circularity"],
                    "aspect_ratio": properties["aspect_ratio"]
                })

        except Exception as e:

            record["error"] = str(e)

        records.append(record)

    results = pd.DataFrame(records)

    print("Total images:", len(results))
    print("Successful extractions:",
          results["extraction_success"].sum())
    print("Correct classifications:",
          results["correct"].sum())
    print("Execution errors:",
          results["error"].notna().sum())

    print(f"Extraction rate: "
          f"{results['extraction_success'].mean():.2%}")

    print(f"Classification accuracy: "
          f"{results['correct'].mean():.2%}")

    pd.testing.assert_frame_equal(
        reference.reset_index(drop=True),
        results.reset_index(drop=True),
        check_dtype=False,
        check_exact=True
    )

    print("Recorded-result reproduction: PASS")

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    results = evaluate()

    if args.output is not None:

        if args.output.exists():
            raise FileExistsError(args.output)

        results.to_csv(args.output, index=False)

        print("Results saved:", args.output)
