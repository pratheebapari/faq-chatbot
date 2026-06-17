# FAQ Chatbot 🤖

An NLP-based FAQ chatbot that finds the most similar question from a dataset and returns its answer using **TF-IDF vectorization** and **cosine similarity**.

## Features
- Text preprocessing with NLTK (tokenization, stopword removal)
- TF-IDF vectorization using Scikit-learn
- Cosine similarity matching
- Match confidence score with visual bar
- Clean chat bubble UI

## Tech Stack
- Python, Flask
- NLTK, Scikit-learn
- HTML, CSS, JavaScript

## Setup & Run

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install flask nltk scikit-learn

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"

# Run the app
python app.py