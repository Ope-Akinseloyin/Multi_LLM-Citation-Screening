import pandas as pd
from transformers import pipeline
from tqdm import tqdm


def soft_sentiment_score(text, classifier, candidate_labels):
    try:
        classification = classifier(text, candidate_labels)
        return classification['scores'][0] if classification['labels'][0] == 'Positive' else classification['scores'][1]
    except Exception as e:
        raise RuntimeError(f"Error calculating soft sentiment score: {e}")


def hard_sentiment_score(text, classifier, candidate_labels):
    try:
        classification = classifier(text, candidate_labels)
        if classification['labels'][0] == 'Positive':
            return 1
        elif classification['labels'][0] == 'Neutral':
            return 0.5
        else:
            return 0
    except Exception as e:
        raise RuntimeError(f"Error calculating hard sentiment score: {e}")


def rank_and_sort_csv(input_path, output_csv_path, ranking_mode, sentiment_mode, qa_model, embedding_model, error_log,
                      embedding_file=None):
    # Load data from CSV file
    try:
        data = pd.read_csv(input_path)
    except Exception as e:
        error_log.append({'file': input_path, 'operation': 'Loading CSV', 'error': str(e)})
        return

    # Load embedding data if provided
    if embedding_file:
        try:
            embedding_data = pd.read_csv(embedding_file)
            embed = [f'{embedding_model}_query{i}' for i in range(1, 6)]
            embedding_data = embedding_data[['PMID', f'{embedding_model}_criteria_score'] + embed]
            # Merge embedding data with main data
            # Assuming there's a common identifier column, like 'cochrane_id'
            if 'PMID' in data.columns and 'PMID' in embedding_data.columns:
                data = pd.merge(data, embedding_data, on='PMID', how='left')
            else:
                # If there's no common ID, try to merge by index
                for col in embedding_data.columns:
                    if col not in data.columns:  # Avoid duplicate columns
                        data[col] = embedding_data[col].values
        except Exception as e:
            error_log.append({'file': embedding_file, 'operation': 'Loading Embedding File', 'error': str(e)})

    # Check if sentiment columns already exist
    sentiment_columns = [f'sentiment{i}' for i in range(1, 6)]
    sentiment_exists = all(col in data.columns for col in sentiment_columns)

    # Initialize classifier if sentiment columns don't exist
    if not sentiment_exists:
        try:
            classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0)
        except Exception as e:
            error_log.append({'file': input_path, 'operation': 'Initializing Classifier', 'error': str(e)})
            return

        # Define candidate labels and sentiment function
        if sentiment_mode == 'soft':
            candidate_labels = ['Positive', 'Negative']
            sentiment_score = soft_sentiment_score
        elif sentiment_mode == 'hard':
            candidate_labels = ['Positive', 'Neutral', 'Negative']
            sentiment_score = hard_sentiment_score
        else:
            error_log.append(
                {'file': input_path, 'operation': 'Sentiment Mode Selection', 'error': 'Invalid sentiment mode'})
            return

        # Calculate sentiment scores
        for i in range(1, 6):
            try:
                data[f'sentiment{i}'] = data[f'{qa_model}_question{i}_answer'].apply(
                    lambda x: sentiment_score(x, classifier, candidate_labels)
                )
            except Exception as e:
                error_log.append(
                    {'file': input_path, 'question': i, 'operation': 'Calculating Sentiment', 'error': str(e)})
                data[f'sentiment{i}'] = None

    # Calculate scores based on ranking mode
    data[sentiment_columns] = data[sentiment_columns].fillna(0.5)
    try:
        if ranking_mode == 'QA':
            data['score'] = data[sentiment_columns].mean(axis=1)
        elif ranking_mode == 'confidence':
            data['score'] = sum(
                data[f'sentiment{i}'] * data[f'{qa_model}_question{i}_confidence'] for i in range(1, 6)
            ) / 5
        elif ranking_mode == 'criteria':
            data['score'] = (data[sentiment_columns].mean(axis=1) + data[f'{embedding_model}_criteria_score']) / 2
        elif ranking_mode == 'question':
            data['score'] = sum(
                (data[f'sentiment{i}'] + data[f'{embedding_model}_query{i}']) / 2 for i in range(1, 6)
            ) / 5
        elif ranking_mode == 'composite':
            data['score'] = (sum(
                (data[f'sentiment{i}'] + data[f'{embedding_model}_query{i}']) / 2 for i in range(1, 6)
            ) / 5 + data[f'{embedding_model}_criteria_score']) / 2
        elif ranking_mode == 'Question Cosine':
            data['score'] = data[[f'{embedding_model}_query{i}' for i in range(1, 6)]].mean(axis=1)
        elif ranking_mode == 'composite Cosine':
            data['score'] = (data[[f'{embedding_model}_query{i}' for i in range(1, 6)]].mean(axis=1) +
                             data[f'{embedding_model}_criteria_score']) / 2
        elif ranking_mode == 'Criteria Cosine':
            data['score'] = data[f'{embedding_model}_criteria_score']
        else:
            raise ValueError("Invalid ranking mode")
    except Exception as e:
        error_log.append({'file': input_path, 'operation': 'Score Calculation', 'error': str(e)})
        return

    # Sort the data by score and save
    try:
        data_sorted = data.sort_values(by='score', ascending=False)
        data_sorted.to_csv(output_csv_path, index=False)
        print(f"Data successfully saved to {output_csv_path}")
    except Exception as e:
        error_log.append({'file': output_csv_path, 'operation': 'Saving File', 'error': str(e)})


# Define intervention data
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
        ]
    }

# Main execution
if __name__ == "__main__":
    error_log = []  # Initialize error log

    for item in tqdm(DTA['data']):
        # You can set the embedding file path here
        embedding_file = None  # Change to the path of your embedding file if needed
        input_path = f"Answers/Weighted/{item['cochrane_id']}_ranked.csv"
        output_csv_path = f"Answers/Weighted/comp/{item['cochrane_id']}_ranked.csv"
        ranking_mode = "composite"
        sentiment_mode = "soft"
        qa_model = "Adjudicator"
        embedding_model = "GPT"
        query_path = f"Answers/GPT/{item['cochrane_id']}_ranked.csv"

        rank_and_sort_csv(
            input_path,
            output_csv_path,
            ranking_mode,
            sentiment_mode,
            qa_model,
            embedding_model,
            error_log,
            embedding_file=query_path
        )

    # Save the error log to a file
    if error_log:
        try:
            error_df = pd.DataFrame(error_log)
            error_df.to_csv("Answers/Adjudicator/error_log.csv", index=False)
            print("Error log saved to error_log.csv")
        except Exception as e:
            print(f"Failed to save error log: {e}")