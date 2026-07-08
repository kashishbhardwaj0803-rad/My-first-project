import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies_data = {
    'movie_id':,
    'title': ['The Dark Knight', 'Inception', 'Toy Story', 'Finding Nemo', 'Interstellar'],
    'genres': ['Action Thriller Sci-Fi', 'Action Sci-Fi Thriller', 'Animation Children Comedy', 'Animation Children Pixar', 'Sci-Fi Adventure Drama']
}
df_movies = pd.DataFrame(movies_data)

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df_movies['genres'])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

def get_recommendations(title, cosine_sim=cosine_sim):
    idx = df_movies[df_movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:3]
    movie_indices = [i[0] for i in sim_scores]
    return df_movies['title'].iloc[movie_indices].tolist()

target_movie = 'Inception'
print(f"Recommended Movies for '{target_movie}': {get_recommendations(target_movie)}")
