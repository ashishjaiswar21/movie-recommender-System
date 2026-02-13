# import streamlit as st
# import pickle, pandas as pd, requests, os
# from dotenv import load_dotenv 
# from sklearn.metrics.pairwise import cosine_similarity

# # 1. Load Security Key
# load_dotenv()
# API_KEY = os.getenv("API_KEY") 

import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity

API_KEY = st.secrets["API_KEY"]


# 2. Load Data
@st.cache_resource
def load_data():
    return pd.read_pickle('df.pkl'), pickle.load(open('indices.pkl', 'rb')), pickle.load(open('tfidf_matrix.pkl', 'rb'))

df, indices, tfidf_matrix = load_data()

def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
    try:
        data = requests.get(url).json()
        if 'poster_path' in data and data['poster_path']:
            return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
    except:
        pass
    return "https://via.placeholder.com/500x750?text=No+Poster"

def recommend(movie):
    try:
        idx = indices[movie]
        distances = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
        
        recommended_movies = []
        recommended_posters = []
        
        for i in movie_list:
            # SAFETY CHECK: Ensure the suggested index 'i[0]' actually exists in 'df'
            if i[0] < len(df):
                movie_id = df.iloc[i[0]]['id']
                recommended_movies.append(df.iloc[i[0]]['title'])
                recommended_posters.append(fetch_poster(movie_id))
            else:
                st.warning(f"Skipping out-of-sync index: {i[0]}")
                
        return recommended_movies, recommended_posters
    except Exception as e:
        st.error(f"Logic Error: {e}")
        return [], []

# UI Code
st.title('🎬 Movie Recommender System')
selected = st.selectbox("Search for a movie:", df['title'].values)

if st.button('Recommend'):
    names, posters = recommend(selected)
    cols = st.columns(5)
    for i in range(len(names)):
        with cols[i]:
            st.image(posters[i])
            st.caption(names[i])