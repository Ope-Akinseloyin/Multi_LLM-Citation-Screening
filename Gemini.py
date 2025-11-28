import os
import time
import pandas as pd
import google.generativeai as genai
from tqdm import tqdm

safety_settings_NONE = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
]


def get_answers(text, question):
    """
    Get answers from Gemini API for a given abstract and question.
    
    Args:
        text: Abstract text to analyze
        question: Question to answer about the abstract
        
    Returns:
        Formatted answer string
    """
    prompt = f"""You are a researcher screening titles and abstracts of scientific papers for the systematic review '{review_title}'.
    Analyse the abstract below within the brackets and answer the question below. Taking a step-by-step approach towards reasoning and answering the question.
    Question: {question}
    Keep your answers as short as possible. The answer should be in either a positive, neutral, or negative sentiment format. The answer must contain your answer, how you got to your answer (reasoning path), confidence of your anser from 0 to 100 and finally what extra information would make you more confident in your answer.  Format of the answer should be like the example below in text(string) not JSON or Code:

('Answer': (Positive, Neutral or Negative),
'Reasoning path': str,
'Confidence level': float,
'Extra Information': str,
)
    """
    response = model.generate_content([prompt, text], generation_config={"temperature": 0.1},
                                      safety_settings=safety_settings_NONE)
    return response.text.strip()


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


def main(input_path, output_path, question_path):
    """
    Main function to process abstracts and generate answers using Gemini API.
    
    Args:
        input_path: Path to input CSV file
        output_path: Path to output CSV file
        question_path: Path to questions text file
    """
    # Start timing the entire process
    start_time = time.time()
    print(f"\n{'=' * 60}")
    print(f"Starting processing for: {input_path}")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    print(f"{'=' * 60}\n")

    # Configure genai with API key from environment
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable not set")
    
    genai.configure(api_key=api_key)

    global model
    model = genai.GenerativeModel('gemini-2.0-flash')

    global review_title
    # Load data from CSV file
    data = pd.read_csv(input_path)
    review_title = data['Review Title'].iloc[0]

    # Get questions from the user
    questions = extract_questions(file_path=question_path)

    list_abs = data['text'].tolist()

    # Initialize answer lists
    answers = {f'Gemini_question{i + 1}': [''] * len(list_abs) for i in range(5)}

    # Load existing partial data if available
    if os.path.exists(output_path):
        partial_data = pd.read_csv(output_path)
        for key in answers.keys():
            if key in partial_data.columns:
                answers[key] = partial_data[key].tolist()

    # Get answers for each abstract and each question
    max_retries = 3
    for idx, text in enumerate(tqdm(list_abs)):
        for i, question in enumerate(questions):
            if answers[f'Gemini_question{i + 1}'][idx] == '':
                retry_count = 0
                success = False

                while retry_count < max_retries and not success:
                    try:
                        answer = get_answers(text, question)
                        answers[f'Gemini_question{i + 1}'][idx] = answer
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
                            partial_data = data.copy()
                            for key, value in answers.items():
                                partial_data[key] = value
                            partial_data.to_csv(output_path, index=False)
                            print(f"Partial data saved to {output_path}")

    # Add answers to the dataframe
    for key, value in answers.items():
        data[key] = value

    # Save the enriched data to the specified output CSV file
    data.to_csv(output_path, index=False)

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

    main(f"CD012164_Criteria.csv",
         f"Gemini.csv",
         f"CD012164.txt")

    # Calculate and display total time for all datasets
    overall_end_time = time.time()
    total_elapsed_time = overall_end_time - overall_start_time
    hours, remainder = divmod(total_elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n{'#' * 60}")
    print(f"ALL PROCESSING COMPLETE")
    print(f"Overall elapsed time: {int(hours)}h {int(minutes)}m {seconds:.2f}s")
    print(f"{'#' * 60}\n")
