import pandas as pd
import nltk
from nltk.corpus import stopwords
import os
import re

# Download necessary NLTK data
def download_nltk_resources():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords') 

STOP_WORDS = None

def init_nltk():
    global STOP_WORDS
    download_nltk_resources()
    STOP_WORDS = set(stopwords.words('english'))


def clean_text(text):
    text = text.lower()
    
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    tokens = text.split()
    
    filtered_tokens = [
        word for word in tokens
        if word not in STOP_WORDS and len(word) > 2
    ]
    
    return " ".join(filtered_tokens)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) # Point to the data folder relative to this script 
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "..", "data", "train_df.csv")

def get_processed_data(file_path=DEFAULT_DATA_PATH):
    init_nltk()
    
    if not os.path.exists(file_path): 
        raise FileNotFoundError(f"Could not find dataset at {file_path}")
    
    print("Reading CSV...")
    print("File path:", file_path)
    print("File exists:", os.path.exists(file_path))
    print("File size (bytes):", os.path.getsize(file_path))
    df = pd.read_csv(file_path, engine='python', encoding='utf-8', on_bad_lines='skip')
    print("done reading") 
    
    if 'text' not in df.columns:
        raise ValueError("Dataset must contain a 'text' column")

    print("Starting preprocessing...")

    df['clean_text'] = df['text'].apply(lambda x: clean_text(str(x)))

    print("Preprocessing completed.")

    try:
        df.to_csv("../data/train_df.csv", index=False)
        print("File saved successfully!")

    except Exception as e:
        print("Failed to save file.")
        print("Error:", e)
    
    return df


if __name__ == "__main__":
    df = get_processed_data()
    print(df.columns)