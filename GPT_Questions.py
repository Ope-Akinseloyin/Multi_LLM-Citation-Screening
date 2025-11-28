import json
import pandas as pd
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


def generate_and_save_questions(path, out_path):
    """
    Generate screening questions based on review criteria using GPT.
    
    Args:
        path: Path to input CSV file containing review criteria
        out_path: Path to output text file for generated questions
    """
    # Load data from CSV file
    data = pd.read_csv(path)
    criteria = data['Review Criteria'].iloc[0]

    # Get API key from environment variable
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    # Generate questions based on the review criteria
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a researcher screening titles and abstracts of scientific papers"},
            {"role": "user",
             "content": f"Using the inclusion criteria in the brackets generate 5 unique yes or no questions which encompass the entire inclusion criteria without any duplicate or unnecessary questions to ascertain if papers meet the inclusion criteria ({criteria}). Always keep the conjunction statements together."}
        ],
        temperature=0.1,
        max_tokens=1024
    )

    questions = response.choices[0].message.content.strip().split('\n')

    # Save generated questions to a text file
    with open(out_path, 'w', encoding="utf-8") as f:
        for question in questions:
            f.write(question + '\n')
    print(f"Finished {path}")


if __name__ == "__main__":
    for item in DTA['data']:
        generate_and_save_questions(f"{item['cochrane_id']}.csv", f"Questions/{item['cochrane_id']}.txt")
