import streamlit as st
import pickle
import pandas as pd
import requests
import os
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 1️⃣ Load API Key
# -----------------------------
load_dotenv()
API_KEY = os.getenv("API_KEY")

# -----------------------------
# 2️⃣ Load Data (Cached)
# -----------------------------
@st.cache_resource
def load_data():
    df = pd.read_pickle('df.pkl')
    indices = pickle.load(open('indices.pkl', 'rb'))
    tfidf_matrix = pickle.load(open('tfidf_matrix.pkl', 'rb'))
    return df, indices, tfidf_matrix

df, indices, tfidf_matrix = load_data()

# -----------------------------
# 3️⃣ Fetch Movie Poster
# -----------------------------
def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
    try:
        data = requests.get(url).json()
        if data.get('poster_path'):
            return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
    except:
        pass
    return "https://via.placeholder.com/500x750?text=No+Poster"

# -----------------------------
# 4️⃣ Recommendation Function
# -----------------------------
def recommend(title, n=10):
    if title not in indices:
        return [], []

    idx = indices[title]

    sim_score = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    similar_idx = sim_score.argsort()[::-1][1:n+20]

    # Safety filter
    valid_idx = [i for i in similar_idx if i < len(df)]

    recommendations = df.iloc[valid_idx].copy()

    recommendations = recommendations.sort_values(
        by=['vote_average', 'popularity'],
        ascending=False
    )

    top_movies = recommendations.head(n)

    recommended_movies = []
    recommended_posters = []

    for _, row in top_movies.iterrows():
        recommended_movies.append(row['title'])
        recommended_posters.append(fetch_poster(row['id']))

    return recommended_movies, recommended_posters

# -----------------------------
# 5️⃣ UI Section
# -----------------------------
st.set_page_config(page_title="Movie Recommender", layout="wide")

st.title("🎬 Movie Recommender System")

selected = st.selectbox(
    "Search for a movie:",
    sorted(df['title'].unique())
)

if st.button("Recommend"):
    with st.spinner("Finding best movies for you... 🎥"):
        names, posters = recommend(selected)

    cols = st.columns(min(len(names), 5))


    for i in range(min(len(names), 5)):
        with cols[i]:
            st.image(posters[i])
            st.caption(names[i])
