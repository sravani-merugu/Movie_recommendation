import streamlit as st
from movie_recommender import MovieRecommender
import time

# Set page config
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Initialize the recommender
@st.cache_resource
def get_recommender():
    recommender = MovieRecommender()
    recommender.load_data()
    recommender.create_similarity_matrix()
    return recommender

# Add custom CSS
st.markdown("""
    <style>
    .movie-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    .similarity-score {
        color: #0066cc;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# Title and description
st.title("🎬 Movie Recommendation System")
st.markdown("""
This system helps you discover movies similar to your favorites! 
Simply select a movie from the dropdown menu, and we'll show you similar movies you might enjoy.
""")

# Initialize recommender
with st.spinner("Loading movie data..."):
    recommender = get_recommender()

# Create movie selector
movies = recommender.get_all_movies()
selected_movie = st.selectbox(
    "Select a movie you like:",
    options=movies,
    index=None,
    placeholder="Choose a movie..."
)

# Get and display recommendations
if selected_movie:
    with st.spinner("Finding similar movies..."):
        recommendations = recommender.get_recommendations(selected_movie)
    
    if recommendations:
        st.subheader(f"Movies similar to '{selected_movie}':")
        
        # Create two columns
        col1, col2 = st.columns(2)
        
        # Display recommendations in two columns
        for idx, movie in enumerate(recommendations):
            with col1 if idx % 2 == 0 else col2:
                st.markdown(f"""
                <div class="movie-card">
                    <h3>{movie['title']}</h3>
                    <p><strong>Genres:</strong> {movie['genres']}</p>
                    <p><span class="similarity-score">Similarity Score: {movie['similarity_score']:.2f}</span></p>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.error("No recommendations found for this movie.")

# Add footer
st.markdown("---")
st.markdown("Built with ❤️ using Python and Streamlit") 