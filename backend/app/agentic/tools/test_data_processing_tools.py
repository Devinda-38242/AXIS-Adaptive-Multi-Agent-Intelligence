
import pandas as pd

from app.agentic.tools.data_processing_tools import (
    inspect_dataset,
    clean_dataset,
)


def main():
    # Sample dataset containing duplicates and missing values.
    df = pd.DataFrame({
        "student_id": [1, 2, 3, 3, 5],
        "age": [20, 21, None, 22, 23],
        "study_hours": [5.5, 7.0, 4.5, 4.5, None],
        "exam_score": [75, 82, 68, 68, 91],
    })

    print("\n--- ORIGINAL DATASET ---")
    print(df)

    print("\n--- DATASET INSPECTION ---")
    print(inspect_dataset(df))

    cleaned_df, report = clean_dataset(
        df,
        remove_duplicates=True,
        missing_strategy="fill",
    )

    print("\n--- PROCESSED DATASET ---")
    print(cleaned_df)

    print("\n--- PROCESSING REPORT ---")
    print(report)

    print("\n--- ORIGINAL DATASET PRESERVATION ---")
    print(f"Original rows: {len(df)}")
    print("Original dataset remains unchanged.")


if __name__ == "__main__":
    main()
