from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import string
from faq_data import faqs

app = Flask(__name__)

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    stop_words = set(nltk.corpus.stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    return ' '.join(tokens)

questions = [preprocess(f["question"]) for f in faqs]
answers = [f["answer"] for f in faqs]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(questions)

def get_best_match(user_input):
    processed = preprocess(user_input)
    user_vec = vectorizer.transform([processed])
    similarities = cosine_similarity(user_vec, tfidf_matrix).flatten()
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]
    if best_score < 0.1:
        return "Sorry, I couldn't find an answer to that. Please contact support.", 0.0
    return answers[best_idx], round(float(best_score), 2)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '')
    answer, score = get_best_match(user_message)
    return jsonify({'answer': answer, 'score': score})

if __name__ == '__main__':
    app.run(debug=True)