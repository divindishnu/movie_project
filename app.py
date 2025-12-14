from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import traceback

app = Flask(__name__)
CORS(app)

# --- Global variables ---
df = None
embeddings = None
model = None

@app.route('/')
def index():
    return render_template('index.html')

def load_and_prepare_data():
    global df, embeddings, model
    try:
        df = pd.read_csv('movies_updated.csv')

        # Combine important text features into one column
        df.fillna('', inplace=True)
        df['text_features'] = (
            df['name'] + ' ' +
            df['genre'] + ' ' +
            df['director'] + ' ' +
            df['writer'] + ' ' +
            df['star']
        )

        print("Loading AI model (this may take a few seconds)...")
        model = SentenceTransformer('all-MiniLM-L6-v2')  # small but powerful model
        print("Encoding movie features...")
        embeddings = model.encode(df['text_features'].tolist(), show_progress_bar=True)

        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading data or model: {e}")
        print(traceback.format_exc())

@app.route('/movies')
def get_movies():
    return jsonify(sorted(df['name'].tolist()))

@app.route('/recommend', methods=['GET'])
def recommend():
    movie_title = request.args.get('movie')
    if not movie_title:
        return jsonify({"error": "Please provide a movie name"}), 400

    try:
        if movie_title not in df['name'].values:
            return jsonify({"error": f"Movie '{movie_title}' not found"}), 404

        idx = df[df['name'] == movie_title].index[0]
        movie_vector = embeddings[idx].reshape(1, -1)

        similarities = cosine_similarity(movie_vector, embeddings)[0]
        similar_indices = similarities.argsort()[::-1][1:11]

        recommended = df.iloc[similar_indices][['name', 'genre', 'director', 'star', 'year', 'score']]
        return jsonify(recommended.to_dict(orient='records'))

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({"error": "Server error during recommendation"}), 500


if __name__ == '__main__':
    load_and_prepare_data()
    app.run(debug=True, port=5000)
