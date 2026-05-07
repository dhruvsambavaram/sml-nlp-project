from datasets import load_dataset
import pandas as pd

def load_data():
    dataset = load_dataset("fancyzhx/ag_news")
    
    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])
    
    return train_df, test_df

def load_training_data():
    l_train_df, _ = load_data()
    samples_per_class = 2000

    train_df = pd.concat([
        group.sample(n=samples_per_class, random_state=42)
        for _, group in l_train_df.groupby("label")
    ])

    train_df = train_df.reset_index(drop=True)
    try:
        train_df.to_csv("../data/train_df.csv", index=False)
        print("File saved successfully!")

    except Exception as e:
        print("Failed to save file.")
        print("Error:", e)

    return train_df

if __name__ == "__main__":
    train_df = load_training_data()
    print(train_df["label"].value_counts())
    print(train_df.columns)



