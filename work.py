import openpyxl
import numpy as np
import pandas as pd
from collections import OrderedDict
from operator import itemgetter
from sklearn.metrics import average_precision_score
import os


def rank_of_last_pos_doc_at_x_recall(indexes_with_predicted_distances, y_test, recall_threshold):
    """
    Find the rank of the last relevant document needed to achieve a certain recall.
    """
    # Find total number of positives in dataset
    unique, counts = np.unique(y_test, return_counts=True)
    total_number_of_positives = dict(zip(unique, counts))[1]

    tp = 0
    for rank, index in enumerate(indexes_with_predicted_distances):
        if y_test[index] == 1.0:
            tp += 1
        recall = tp / total_number_of_positives
        if recall >= recall_threshold:
            last_pos_doc = rank + 1
            return last_pos_doc


def compute_wss(indexes_with_predicted_distances, y_test):
    """
    Compute Work Saved over Sampling (WSS) at 95% and 100% recall.
    """
    # Number of documents
    N = len(y_test)

    # Last relevant document for 100% recall
    last_rel_doc = rank_of_last_pos_doc_at_x_recall(indexes_with_predicted_distances, y_test, recall_threshold=1.0)

    # Last relevant document for 95% recall
    last_rel_doc_95 = rank_of_last_pos_doc_at_x_recall(indexes_with_predicted_distances, y_test, recall_threshold=0.95)

    wss_100 = float(N - last_rel_doc) / float(N)
    wss_95 = (float(N - last_rel_doc_95) / float(N)) - 0.05

    return wss_95, wss_100


def calculate_metrics(data):
    """
    Calculate all required metrics: WSS95, WSS100, MAP, and recall percentages.
    """
    y_test = data['Status']

    test_indexes_with_distances = {index: prediction for index, prediction in enumerate(data['score'])}
    test_indexes_with_distances = OrderedDict(
        sorted(test_indexes_with_distances.items(), key=itemgetter(1), reverse=True))

    wss_95, wss_100 = compute_wss(indexes_with_predicted_distances=test_indexes_with_distances, y_test=y_test)
    MAP = average_precision_score(y_test, data['score'])

    posi = data[data['Status'] == 1].shape[0]
    recall_at_percents = {}

    for percent in [5, 10, 20, 30, 40, 50, 60]:
        threshold = data.shape[0] * (percent / 100)
        amount = data[(data['rank'] <= threshold) & (data['Status'] == 1)].shape[0]
        recall_at_percents[f'R@{percent}%'] = amount / posi

    return {
        'MAP': MAP,
        'WSS95': wss_95,
        'WSS100': wss_100,
        **recall_at_percents
    }


def append_to_excel(output_path, topic, model, metrics):
    """
    Append the calculated metrics to an existing Excel file or create a new one.
    """
    # Define the structure of the new row
    new_row = {
        'Topics': topic,
        'Models': model,
        'L_Rel': metrics['L_Rel'],
        'MAP': metrics['MAP'],
        **{k: metrics[k] for k in sorted(metrics.keys()) if k.startswith('R@')},
        'WSS95': metrics['WSS95'],
        'WSS100': metrics['WSS100']
    }

    # Check if the Excel file exists
    if os.path.exists(output_path):
        with pd.ExcelWriter(output_path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
            df = pd.DataFrame([new_row])
            df.to_excel(writer, sheet_name='Sheet1', index=False, header=False,
                        startrow=writer.sheets['Sheet1'].max_row)
    else:
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df = pd.DataFrame([new_row])
            df.to_excel(writer, sheet_name='Sheet1', index=False)


def main(input_path, output_path, topic):
    # Get user inputs
    input_path = input_path
    output_path = output_path

    # Load data
    data = pd.read_csv(input_path)
    data['rank'] = data['score'].rank(ascending=False, method='first')
    data = data.sort_values(by='score', ascending=False)

    # Calculate metrics
    metrics = calculate_metrics(data)
    metrics['L_Rel'] = data[data['Status'] == 1].iloc[-1]['rank']

    # Extract topic and model information
    topic = topic
    model = 'Ensemble2'

    # Append results to Excel
    append_to_excel(output_path, topic, model, metrics)
    print(f"Metrics for {model} appended to {output_path}.")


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

if __name__ == "__main__":
    for item in DTA['data']:
        input_path = f"Answers/Combined/{item['cochrane_id']}_ranked.csv"
        output_csv_path = f"Results/Combine.xlsx"
        main(input_path, output_csv_path, item["cochrane_id"])
