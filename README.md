# LLM-Based Systematic Review Screening

An automated system for screening scientific paper abstracts in systematic reviews using multiple Large Language Models (LLMs) with ensemble adjudication.

## Overview

This project implements a multi-model approach to systematic review screening, utilizing Claude (Anthropic), GPT (OpenAI), and Gemini (Google) to analyze scientific abstracts. The system includes:

- **Individual Model Screening**: Each LLM independently evaluates abstracts against inclusion criteria
- **Consensus Building**: Models review each other's answers to refine their assessments
- **Adjudication**: A senior model synthesizes all responses to produce final recommendations
- **Ranking & Evaluation**: Advanced ranking algorithms and performance metrics (WSS, MAP, Recall@X%)

## Features

- ✅ Multi-model ensemble approach with Claude, GPT, and Gemini
- ✅ Automated question generation from review criteria
- ✅ Semantic similarity scoring using embeddings
- ✅ Consensus-based decision making
- ✅ Comprehensive evaluation metrics (WSS@95%, WSS@100%, MAP, Recall)
- ✅ Automatic retry logic with error handling
- ✅ Progress saving for interrupted runs
- ✅ Detailed timing and performance tracking

## Architecture

```
┌─────────────────┐
│ Review Criteria │
│   & Questions   │
└────────┬────────┘
         │
    ┌────▼─────┬──────────┬─────────┐
    │          │          │         │
┌───▼───┐ ┌───▼───┐ ┌───▼────┐    │
│Claude │ │  GPT  │ │ Gemini │    │
│ Model │ │ Model │ │ Model  │    │
└───┬───┘ └───┬───┘ └───┬────┘    │
    │         │         │          │
    └─────────┴─────────┴──────────┘
              │
         Consensus Round
              │
    ┌─────────▼──────────┐
    │   Adjudicator      │
    │  (Senior Model)    │
    └─────────┬──────────┘
              │
    ┌─────────▼──────────┐
    │ Ranking & Metrics  │
    └────────────────────┘
```

## Installation

### Prerequisites

- Python 3.8+
- API keys for:
  - Anthropic (Claude)
  - OpenAI (GPT)
  - Google AI (Gemini)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/systematic-review-llm-screening.git
cd systematic-review-llm-screening
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure API keys:
```bash
cp .env.example .env
# Edit .env and add your API keys
```

Alternatively, set environment variables:
```bash
export ANTHROPIC_API_KEY="your_anthropic_key"
export OPENAI_API_KEY="your_openai_key"
export GOOGLE_API_KEY="your_google_key"
```

## Usage

### 1. Prepare Your Data

Your input CSV should contain:
- `PMID`: PubMed ID
- `Title`: Paper title
- `Abstract`: Paper abstract
- `Review Title`: Systematic review title
- `Review Criteria`: Inclusion/exclusion criteria
- `Status`: Ground truth label (1 for include, 0 for exclude)

### 2. Generate Screening Questions

```bash
python GPT_Questions.py
```

This generates 5 yes/no questions from your review criteria.

### 3. Generate Embeddings (Optional)

```bash
python GPT_Criteria.py
```

Creates semantic embeddings for similarity-based screening.

### 4. Run Individual Models

```bash
# Claude screening
python Claude.py

# GPT screening
python GPT.py

# Gemini screening
python Gemini.py
```

Each script:
- Reads abstracts from CSV
- Answers screening questions
- Saves results with confidence scores and reasoning

### 5. Consensus Round

```bash
# Each model reviews others' answers
python Claude_2.py
python GPT2.py
python Gemini_2.py
```

### 6. Adjudication

```bash
python Adjudicator.py
```

The adjudicator model:
- Reviews all models' responses
- Selects the best answer
- Provides ratings and justifications

### 7. Ranking & Evaluation

```bash
python Rank.py
python work.py
```

Generates rankings and calculates performance metrics.

## File Descriptions

### Core Screening Scripts

- **`Claude.py`**: Initial screening using Claude 3 Haiku
- **`Claude_2.py`**: Claude's consensus round with peer review
- **`Gemini.py`**: Initial screening using Gemini 2.0 Flash
- **`Gemini_2.py`**: Gemini's consensus round with peer review
- **`GPT.py`**: Initial screening using GPT-4o-mini with embeddings
- **`GPT2.py`**: GPT's consensus round with peer review
- **`Adjudicator.py`**: Final adjudication using Gemini 2.5 Pro

### Utility Scripts

- **`GPT_Questions.py`**: Generates screening questions from criteria
- **`GPT_Criteria.py`**: Creates embeddings and similarity scores
- **`Rank.py`**: Ranks papers using various algorithms
- **`work.py`**: Calculates evaluation metrics (WSS, MAP, Recall)

## Configuration

### Model Settings

Each model uses:
- **Temperature**: 0.1 (low randomness for consistency)
- **Max Tokens**: 1500
- **Retry Logic**: 3 attempts with 5-second delays

### Models Used

- **Claude**: `claude-3-haiku-20240307`
- **GPT**: `gpt-4o-mini`
- **Gemini**: `gemini-2.0-flash`, `gemini-2.5-pro` (adjudicator)

## Output Format

Models provide structured responses:

```
('Answer': Positive/Neutral/Negative,
'Reasoning path': <explanation>,
'Confidence level': 0.0-1.0,
'Extra Information': <what would increase confidence>
)
```

Adjudicator adds:
```
'Gemini's Rating': 0.0-1.0,
'Claude's Rating': 0.0-1.0,
'GPT's Rating': 0.0-1.0,
'Which colleague has the best answer': <name>,
'Reason for best answer': <explanation>
```

## Evaluation Metrics

The system calculates:

- **WSS@95%**: Work Saved over Sampling at 95% recall
- **WSS@100%**: Work Saved over Sampling at 100% recall
- **MAP**: Mean Average Precision
- **R@X%**: Recall at X% of corpus (5%, 10%, 20%, 30%, 40%, 50%, 60%)
- **L_Rel**: Rank of last relevant document

## Example Workflow

```python
# 1. Generate questions
python GPT_Questions.py

# 2. Create embeddings
python GPT_Criteria.py

# 3. Initial screening (parallel execution possible)
python Claude.py &
python GPT.py &
python Gemini.py &
wait

# 4. Consensus round
python Claude_2.py &
python GPT2.py &
python Gemini_2.py &
wait

# 5. Adjudication
python Adjudicator.py

# 6. Evaluation
python Rank.py
python work.py
```

## Data Privacy & Security

⚠️ **Important Security Notes**:
- Never commit API keys to version control
- Use environment variables or `.env` files (excluded from git)
- The `.gitignore` file excludes sensitive data and credentials
- Review data privacy requirements before processing sensitive documents

## Performance Considerations

- **API Rate Limits**: Scripts include retry logic and delays
- **Cost**: Each abstract requires multiple API calls (can be expensive for large datasets)
- **Time**: Processing 100 abstracts takes approximately 30-60 minutes
- **Resumability**: Scripts save progress to allow resuming interrupted runs

## Troubleshooting

### Common Issues

**Import Errors**:
```bash
pip install --upgrade -r requirements.txt
```

**API Key Errors**:
- Verify keys are set in environment or `.env` file
- Check key validity with provider's dashboard

**Out of Memory**:
- Process smaller batches
- Use lighter models (e.g., Haiku instead of Sonnet)

**Rate Limiting**:
- Increase retry delays in scripts
- Process smaller batches
- Use multiple API keys with rotation

## Citation

If you use this code in your research, please cite:

```bibtex
@software{llm_systematic_review_screening,
  title={LLM-Based Systematic Review Screening},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/systematic-review-llm-screening}
}
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Cochrane Collaboration for systematic review datasets
- Anthropic, OpenAI, and Google for LLM APIs
- Contributors to the systematic review automation field

## Contact

For questions or collaboration:
- Open an issue on GitHub
- Email: your.email@example.com

## Roadmap

- [ ] Add support for more LLMs (Llama, Mistral)
- [ ] Implement active learning for efficient screening
- [ ] Add web interface for easier usage
- [ ] Support for full-text screening
- [ ] Integration with reference management tools
- [ ] Real-time collaboration features
- [ ] Enhanced visualization of results

---

**Note**: This is research software. Always validate results with domain experts before making final inclusion/exclusion decisions in systematic reviews.
