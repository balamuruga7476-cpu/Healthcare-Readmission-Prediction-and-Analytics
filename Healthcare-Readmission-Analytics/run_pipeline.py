from src.data_processing import load_raw_data, clean_data, save_processed_data, prepare_model_data
from src.eda import create_eda_outputs
from src.modeling import train_and_evaluate

def main():
    print("Loading original hospital encounter records...")
    raw = load_raw_data()
    print(f"Raw dataset: {raw.shape[0]:,} rows × {raw.shape[1]} columns")

    print("Cleaning and preparing analytical dataset...")
    cleaned = clean_data(raw)
    processed_path = save_processed_data(cleaned)
    print(f"Cleaned dataset saved to: {processed_path}")
    print(f"Cleaned dataset: {cleaned.shape[0]:,} rows × {cleaned.shape[1]} columns")

    print("Generating exploratory analysis...")
    summary = create_eda_outputs(cleaned)
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("Training and evaluating the readmission model...")
    X, y, groups = prepare_model_data(raw, cleaned)
    metrics = train_and_evaluate(X, y, groups)
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nPipeline completed. Review reports/ and artifacts/.")

if __name__ == "__main__":
    main()
