import numpy as np
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
import os

DTA = {
    "data": [
        {"cochrane_id": "CD008874"},
        {"cochrane_id": "CD009044"},
        {"cochrane_id": "CD011686"},
        {"cochrane_id": "CD012080"},
        {"cochrane_id": "CD012233"},
        {"cochrane_id": "CD012567"},
        {"cochrane_id": "CD012669"},
        {"cochrane_id": "CD012768"},
        {"cochrane_id": "CD012661"},
        {"cochrane_id": "CD011787"},
        {"cochrane_id": "CD011558"}
    ]
}


def main(input_path, output_path):
    """
    Generate embeddings for abstracts and calculate similarity scores with criteria.
    
    Args:
        input_path: Path to input CSV file
        output_path: Path to output CSV file
    """
    # Get API key from environment variable
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    # Load data from CSV file
    data = pd.read_csv(input_path)
    data.dropna(inplace=True)
    data = data[['Topic', 'PMID', 'Status', 'Review Title', 'Review Criteria', 'Title', 'Abstract']]

    # Concatenate Abstract and Title into a single text field
    data['text'] = data['Abstract'] + ' ' + data['Title'] + '.'
    criteria = data['Review Criteria'].iloc[0]
    data.reset_index(inplace=True)

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    # Function to get embeddings
    def get_embedding(text, model="text-embedding-3-large"):
        text = text.replace("\n", " ")
        return client.embeddings.create(input=text, model=model).data[0].embedding

    # Apply the get_embedding function to the text column
    data['GPT_embedding'] = data['text'].apply(lambda x: get_embedding(x))

    # Get the embedding for the criteria
    criteria_embed = get_embedding(criteria)

    # Function to calculate cosine similarity
    def calculate_cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # Function to score the embeddings against the criteria
    def label_score(review_embedding):
        return calculate_cosine_similarity(review_embedding, criteria_embed)

    # Apply the label_score function to the embeddings
    data['GPT_criteria_score'] = data['GPT_embedding'].apply(label_score)

    # Save the data to the specified output CSV file
    data.to_csv(output_path, index=False)
    print(f"Data successfully saved to {output_path}")


if __name__ == "__main__":
    for item in tqdm(DTA['data']):
        print(item['cochrane_id'])
        main(f"{item['cochrane_id']}.csv", f"Criteria/{item['cochrane_id']}_Criteria.csv")
