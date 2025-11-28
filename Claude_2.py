import pandas as pd
import anthropic
import os
import time
from tqdm import tqdm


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


def get_answers(text, question, claude_answer, gemini_answer, gpt_answer):
    """
    Get revised answers from Claude API considering previous responses from all models.
    
    Args:
        text: Abstract text to analyze
        question: Question to answer
        claude_answer: Claude's previous answer
        gemini_answer: Gemini's answer
        gpt_answer: GPT's answer
        
    Returns:
        Revised formatted answer string
    """
    prompt = [
        {"role": "user",
         "content": f"""Analyse the abstract below within the brackets and answer the question below. Taking a step-by-step approach towards reasoning and answering the question.
                Question: {question}
                Abstract: {text}"""},
        {"role": "assistant",
         "content": f"{claude_answer}"},
        {"role": "user",
         "content": f"""Also take into consideration your previous answer, confidence and reason. As well as the answers, confidence and reasons giving to you by your colleagues Gemini and GPT
    GPT Answer: {gpt_answer}
    Gemini Answer: {gemini_answer}
    Keep your answers as short as possible. The answer should be in either a positive, neutral, or negative sentiment format. The answer should contain your answer, how you got to your answer (reasoning path), confidence of your answer from 0 to 1 and finally what extra information would make you more confident in your answer.  Format of the answer must be like the example below in text(string) not JSON or Code:

('Answer': (Positive, Neutral or Negative),
'Reasoning path': str,
'Confidence level': float,
'Extra Information': str,
'Does your Previous Answer Change': (Yes, No),
'Why for the change or not in your previous answer': str
)"""}
    ]

    message = client.messages.create(
        model="claude-3-haiku-20240307",
        max_tokens=1500,
        temperature=0.1,
        system=f"You are a researcher screening titles and abstracts of scientific papers for the systematic review '{review_title}'.",
        messages=prompt
    )
    return message.content[0].text.strip()


def main(input_paths, out_path, question_path):
    """
    Main function to process abstracts with multi-model consensus.
    
    Args:
        input_paths: List of paths to input CSV files [Claude, Gemini, GPT]
        out_path: Path to output CSV file
        question_path: Path to questions text file
    """
    # Start timing the entire process
    start_time = time.time()
    print(f"\n{'=' * 60}")
    print(f"Starting processing for: {out_path}")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    print(f"{'=' * 60}\n")

    # Input CSV paths
    input_path1, input_path2, input_path3 = input_paths

    # Load data from the three CSV files
    data1 = pd.read_csv(input_path1)
    data2 = pd.read_csv(input_path2)
    data3 = pd.read_csv(input_path3)

    # Merge data on 'PMID'
    data = data1.merge(data2, on='PMID').merge(data3, on='PMID')

    global review_title
    review_title = data['Review Title'].iloc[0]

    # Initialize Anthropic client
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")
    
    global client
    client = anthropic.Client(api_key=api_key)

    # Get questions from the user
    questions = extract_questions(file_path=question_path)

    # Initialize answer lists
    answers = {f'Claude_question{i + 1}': [''] * len(data) for i in range(5)}

    # Load existing partial data if available
    if os.path.exists(out_path):
        partial_data = pd.read_csv(out_path)
        for key in answers.keys():
            if key in partial_data.columns:
                answers[key] = partial_data[key].tolist()

    # Get answers for each abstract and each question
    max_retries = 3
    for idx, row in tqdm(data.iterrows(), total=data.shape[0]):
        text = row['text']
        for i, question in enumerate(questions):
            if answers[f'Claude_question{i + 1}'][idx] == '':
                retry_count = 0
                success = False

                while retry_count < max_retries and not success:
                    try:
                        answer = get_answers(
                            text,
                            question,
                            row[f'Claude_question{i + 1}'],
                            row[f'GPT_question{i + 1}'],
                            row[f'Gemini_question{i + 1}'],
                        )
                        answers[f'Claude_question{i + 1}'][idx] = answer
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
                            partial_data.to_csv(out_path, index=False)
                            print(f"Partial data saved to {out_path}")

    # Add answers to the dataframe
    for key, value in answers.items():
        data[key] = value

    # Save the enriched data to the specified output CSV file
    data.to_csv(out_path, index=False)

    # Calculate and display elapsed time
    end_time = time.time()
    elapsed_time = end_time - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"\n{'=' * 60}")
    print(f"Data successfully saved to {out_path}")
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
        f"Claude2.csv",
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
