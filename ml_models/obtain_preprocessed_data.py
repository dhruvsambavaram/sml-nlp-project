from src import load_training_data, get_processed_data

if __name__ == "__main__":
    print("Loading data ...")
    train_df = load_training_data()
    print(train_df["label"].value_counts())
    print("\nData loaded.")
    print(train_df.columns)
    print("Preprocessing data ...")
    df = get_processed_data()
    print("\nPreprocessing completed")
    print(df.columns)