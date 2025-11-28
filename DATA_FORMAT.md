# Data Format Documentation

## Input Data Format

### Required CSV Structure

Your input CSV file should contain the following columns:

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `PMID` | int | PubMed ID (unique identifier) | 12345678 |
| `Title` | str | Paper title | "Effect of interventions on outcomes" |
| `Abstract` | str | Paper abstract text | "Background: This study investigated..." |
| `Review Title` | str | Systematic review title | "Interventions for condition X" |
| `Review Criteria` | str | Inclusion/exclusion criteria | "RCTs of adults with condition X..." |
| `Status` | int | Ground truth label (1=include, 0=exclude) | 1 |
| `Topic` | str | Review topic category | "CD012164" |

### Example CSV

```csv
PMID,Title,Abstract,Review Title,Review Criteria,Status,Topic
12345678,"Randomized trial of intervention","Background: This randomized controlled trial examined...","Systematic review of intervention X","Randomized controlled trials in adults with condition Y published after 2000",1,CD012164
87654321,"Observational study results","Methods: We conducted an observational study...","Systematic review of intervention X","Randomized controlled trials in adults with condition Y published after 2000",0,CD012164
```

## Output Data Format

### Model Response Format

Each model produces structured responses in the following format:

```python
('Answer': Positive,  # or Neutral, or Negative
'Reasoning path': "The abstract describes a randomized controlled trial in adults with the target condition, meeting all inclusion criteria.",
'Confidence level': 0.85,  # 0.0 to 1.0
'Extra Information': "The specific intervention dosage would increase confidence."
)
```

### Consensus Round Format

In the second round, models also indicate if they changed their answer:

```python
('Answer': Positive,
'Reasoning path': "After reviewing colleagues' responses, the RCT design confirms inclusion.",
'Confidence level': 0.90,
'Extra Information': "Publication year confirmation would help.",
'Does your Previous Answer Change': No,
'Why for the change or not in your previous answer': "Original assessment was correct based on clear RCT design."
)
```

### Adjudicator Format

The adjudicator provides comprehensive evaluation:

```python
("Answer": Positive,
"Reasoning path": "All three models correctly identified the RCT design and appropriate population.",
"Confidence level": 0.92,
"Extra Information": "Full-text review could confirm all PICO elements.",
"Gemini's Rating": 0.85,
"Claude's Rating": 0.90,
"GPT's Rating": 0.88,
"Which of your colleagues has the best answer": "Claude",
"Reason for best answer": "Most detailed reasoning about inclusion criteria match.",
"Which of your colleagues has the worst answer": "None - all provided quality responses",
"Reason for worst answer": "Minimal differences between responses."
)
```

## Intermediate Files

### After Initial Screening

Files: `Claude.csv`, `GPT.csv`, `Gemini.csv`

These contain original columns plus:
- `Claude_question1` through `Claude_question5`
- `GPT_question1` through `GPT_question5`
- `Gemini_question1` through `Gemini_question5`

### After Consensus Round

Files: `Claude2.csv`, `GPT2.csv`, `Gemini2.csv`

These contain revised answers after peer review.

### After Adjudication

File: `Adjudicator.csv`

Contains all original data plus adjudicator's decisions for each question.

### After Ranking

Files: Various ranked CSV files with additional columns:
- `score`: Overall ranking score (0.0 to 1.0)
- `rank`: Paper's rank in the dataset
- `sentiment1` through `sentiment5`: Sentiment scores for each question

## Questions File Format

Questions are stored in `.txt` files with numbered questions:

```
1. Is this a randomized controlled trial?
2. Does the study include adult participants?
3. Is the target condition present in the study population?
4. Does the study evaluate the intervention of interest?
5. Was the study published after the year 2000?
```

## Embeddings File Format

When using GPT embeddings, additional columns are added:

- `GPT_embedding`: List of floats representing the embedding vector
- `GPT_criteria_score`: Similarity score with review criteria (0.0 to 1.0)
- `GPT_query1` through `GPT_query5`: Similarity scores with each question

## Results File Format

The final results Excel file contains:

| Column | Description |
|--------|-------------|
| `Topics` | Review identifier |
| `Models` | Model/ensemble name |
| `L_Rel` | Rank of last relevant document |
| `MAP` | Mean Average Precision |
| `R@5%` through `R@60%` | Recall at various corpus percentages |
| `WSS95` | Work Saved over Sampling at 95% recall |
| `WSS100` | Work Saved over Sampling at 100% recall |

## Data Validation

### Pre-processing Checks

Before running the screening:

1. **No missing values** in required columns
2. **Status column** contains only 0 and 1
3. **PMID** values are unique
4. **Text fields** are non-empty
5. **Encoding** is UTF-8

### Post-processing Checks

After screening:

1. All questions have responses
2. Confidence levels are between 0 and 1
3. Answers are one of: Positive, Neutral, Negative
4. No responses contain API error messages

## Example Python Code for Data Preparation

```python
import pandas as pd

# Load and validate data
df = pd.read_csv('input.csv')

# Check required columns
required_cols = ['PMID', 'Title', 'Abstract', 'Review Title', 
                 'Review Criteria', 'Status', 'Topic']
assert all(col in df.columns for col in required_cols), "Missing required columns"

# Remove duplicates
df = df.drop_duplicates(subset=['PMID'])

# Create text field
df['text'] = df['Abstract'] + ' ' + df['Title'] + '.'

# Validate Status
assert df['Status'].isin([0, 1]).all(), "Status must be 0 or 1"

# Remove rows with missing abstracts or titles
df = df.dropna(subset=['Abstract', 'Title'])

# Save cleaned data
df.to_csv('cleaned_input.csv', index=False)
print(f"Prepared {len(df)} papers for screening")
```

## Troubleshooting Data Issues

### Common Problems

**Problem**: "Cannot find column 'PMID'"
- **Solution**: Ensure CSV has correct column names (case-sensitive)

**Problem**: "Invalid encoding"
- **Solution**: Save CSV as UTF-8: `df.to_csv('file.csv', encoding='utf-8')`

**Problem**: "Duplicate PMIDs"
- **Solution**: Remove duplicates: `df.drop_duplicates(subset=['PMID'])`

**Problem**: "Empty abstracts"
- **Solution**: Filter out: `df = df[df['Abstract'].str.len() > 50]`

**Problem**: "Model responses contain errors"
- **Solution**: Check API keys, rate limits, and retry logic

## Best Practices

1. **Backup original data** before processing
2. **Version control** your input files
3. **Document preprocessing steps**
4. **Validate after each stage**
5. **Keep intermediate files** for debugging
6. **Use consistent naming conventions**
7. **Include metadata** (date, version, parameters)

## Additional Resources

- [Cochrane Handbook](https://training.cochrane.org/handbook) - Systematic review guidelines
- [PubMed API](https://www.ncbi.nlm.nih.gov/home/develop/api/) - Fetching abstracts
- [Pandas Documentation](https://pandas.pydata.org/docs/) - Data manipulation
