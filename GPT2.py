import numpy as np
import pandas as pd
import os
import time
from tqdm import tqdm
from openai import OpenAI


def extract_questions(file_path):
    """
    Extract numbered questions from a text file.
    
    Args:
        file_path: Path to the text file containing questions
        
    Returns:
        List of extracted questions
    """
    questions = []

    with open(file_path, 'r', encoding='UTF-8') as file:
        for line in file:
            # Strip whitespace and check if line starts with a question number
            line = line.strip()
            if line and line[0].isdigit() and line[1] == '.':
                # Remove question numbering and store the question
                question = line.split('. ', 1)[1].strip()
                questions.append(question)
                print(question)

    return questions


def main(input_paths, output_path, question_path):
    """
    Main function to process abstracts with multi-model consensus.
    
    Args:
        input_paths: List of paths to input CSV files [Claude, Gemini, GPT]
        output_path: Path to output CSV file
        question_path: Path to questions text file
    """
    # Start timing the entire process
    start_time = time.time()
    print(f"\n{'=' * 60}")
    print(f"Starting processing for: {output_path}")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    print(f"{'=' * 60}\n")

    # Get API key from environment variable
    input_path_claude, input_path_gemini, input_path_gpt = input_paths
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    # Load data from all three CSV files
    data_claude = pd.read_csv(input_path_claude)
    data_gemini = pd.read_csv(input_path_gemini)
    data_gpt = pd.read_csv(input_path_gpt)

    # Assuming all files have 'Review Criteria' and 'Review Title' columns
    criteria = data_gpt['Review Criteria'].iloc[0]
    review_title = data_gpt['Review Title'].iloc[0]

    # Initialize OpenAI client
    client = OpenAI(api_key=api_key)

    questions = extract_questions(file_path=question_path)

    # Initialize the answers dictionary
    answers = {f'GPT_question{i + 1}': [''] * len(data_gpt) for i in range(5)}

    # Function to ask questions and get answers
    def get_answers(text, question, gpt_answer, claude_answer, gemini_answer):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "developer",
                 "content": f"You are a researcher screening titles and abstracts of scientific papers for the systematic review '{review_title}'."},
                {"role": "user",
                 "content": f"""Analyse the abstract below within the brackets and answer the question below. Taking a step-by-step approach towards reasoning and answering the question.
                Question: {question}
                Abstract: {text}"""},
                {"role": "assistant",
                 "content": f"{gpt_answer}"},
                {"role": "user",
                 "content": f"""Also take into consideration your previous answer, confidence and reason. As well as the answers, confidence and reasons giving to you by your colleagues Gemini and Claude
    Claude Answer: {claude_answer}
    Gemini Answer: {gemini_answer}
    Keep your answers as short as possible. The answer should be in either a positive, neutral, or negative sentiment format. The answer should contain your answer, how you got to your answer (reasoning path), confidence of your answer from 0 to 1 and finally what extra information would make you more confident in your answer.  Format of the answer must be like the example below in text(string) not JSON or Code:

('Answer': (Positive, Neutral or Negative),
'Reasoning path': str,
'Confidence level': float,
'Extra Information': str,
'Does your Previous Answer Change': (Yes, No),
'Why for the change or not in your previous answer': str
)"""}
            ],
            temperature=0.1,
            max_tokens=1500
        )
        return response.choices[0].message.content.strip()

    # Iterate through the rows of the GPT dataset (assuming they have the same structure across all files)
    max_retries = 3
    for idx, row in tqdm(data_gpt.iterrows(), total=data_gpt.shape[0]):
        text = row['text']  # Assuming the abstract is in the 'text' column

        # Extract corresponding answers and reasons from the other CSV files
        claude_row = data_claude.loc[data_claude['PMID'] == row['PMID']]
        gemini_row = data_gemini.loc[data_gemini['PMID'] == row['PMID']]

        for i, question in enumerate(questions):
            if answers[f'GPT_question{i + 1}'][idx] == '':
                retry_count = 0
                success = False

                while retry_count < max_retries and not success:
                    try:
                        answer = get_answers(
                            text,
                            question,
                            row[f'GPT_question{i + 1}'],
                            claude_row[f'Claude_question{i + 1}'].values[0],
                            gemini_row[f'Gemini_question{i + 1}'].values[0],
                        )
                        answers[f'GPT_question{i + 1}'][idx] = answer
                        success = True
                    except Exception as e:
                        retry_count += 1
                        print(f"\nError on attempt {retry_count}/{max_retries}")
                        print(f"Abstract index: {idx}, Question: {i + 1}")
                        print(f"Error: {e}")

                        if retry_count < max_retries:
                            print(f"Retrying in 5 seconds...")
                            time.sleep(5)
                        else:
                            print(f"Failed after {max_retries} attempts. Moving to next abstract.")
                            # Save data so far to avoid losing progress
                            partial_data = data_gpt.copy()
                            for key, value in answers.items():
                                partial_data[key] = value
                            partial_data.to_csv(output_path, index=False)
                            print(f"Partial data saved to {output_path}")

    # Add answers to the dataframe
    for key, value in answers.items():
        data_gpt[key] = value

    # Save the enriched data to the specified output CSV file
    data_gpt.to_csv(output_path, index=False)

    # Calculate and display elapsed time
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n{'=' * 60}")
    print(f"Data successfully saved to {output_path}")
    print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Total elapsed time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    # Track overall execution time
    overall_start_time = time.time()

    main(
        [f"Claude.csv",
         f"Gemini.csv",
         f"GPT.csv"],
        f"GPT2.csv",
        f"CD012164.txt"
    )

    # Calculate and display total time for all datasets
    overall_end_time = time.time()
    total_elapsed_time = overall_end_time - overall_start_time
    hours, remainder = divmod(total_elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n{'#' * 60}")
    print(f"ALL PROCESSING COMPLETE")
    print(f"Overall elapsed time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"{'#' * 60}\n")
