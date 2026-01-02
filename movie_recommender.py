import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import os
import zipfile
import shutil
from flask import Flask, render_template, request, url_for, redirect

app = Flask(__name__)
recommender = None

class MovieRecommender:
    def __init__(self):
        self.movies_data = None
        self.similarity_matrix = None
        self.tfidf_matrix = None
        
    def download_dataset(self):
        """Download the MovieLens dataset if not already present"""
        try:
            if not os.path.exists('movies.csv'):
                print("Downloading MovieLens dataset...")
                url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
                response = requests.get(url, stream=True)
                response.raise_for_status()  # Raise an exception for bad status codes
                
                # Get total file size
                total_size = int(response.headers.get('content-length', 0))
                
                # Download and save the zip file
                with open('ml-latest-small.zip', 'wb') as f:
                    if total_size == 0:
                        f.write(response.content)
                    else:
                        downloaded = 0
                        for data in response.iter_content(chunk_size=4096):
                            downloaded += len(data)
                            f.write(data)
                            progress = int(50 * downloaded / total_size)
                            print(f"\rDownloading: [{'=' * progress}{' ' * (50-progress)}] {downloaded}/{total_size} bytes", 
                                  end='', flush=True)
                print("\nExtracting files...")
                
                # Extract the zip file
                with zipfile.ZipFile('ml-latest-small.zip', 'r') as zip_ref:
                    zip_ref.extractall('.')
                
                # Move the movies.csv file from the extracted directory to current directory
                extracted_movies_path = os.path.join('ml-latest-small', 'movies.csv')
                if os.path.exists(extracted_movies_path):
                    shutil.move(extracted_movies_path, 'movies.csv')
                    # Clean up the extracted directory
                    shutil.rmtree('ml-latest-small')
                
                # Clean up the zip file
                os.remove('ml-latest-small.zip')
                print("Download and extraction complete!")
            else:
                print("Dataset already exists, using local files.")
                
        except requests.RequestException as e:
            raise Exception(f"Failed to download dataset: {str(e)}")
        except zipfile.BadZipFile:
            if os.path.exists('ml-latest-small.zip'):
                os.remove('ml-latest-small.zip')
            raise Exception("Downloaded file is corrupted. Please try again.")
        except Exception as e:
            raise Exception(f"Error during dataset download: {str(e)}")
        
    def load_data(self):
        """Load and prepare the movies dataset"""
        try:
            # First, ensure we have the dataset
            self.download_dataset()
            
            # Load movies data
            self.movies_data = pd.read_csv('movies.csv')
            
            # Print debugging information
            print("\nDataset loaded successfully!")
            print("Available columns:", self.movies_data.columns.tolist())
            print("\nFirst few rows of the dataset:")
            print(self.movies_data.head())
            print(f"\nTotal number of movies: {len(self.movies_data)}")
            
            # Create combined features using available columns
            if 'genres' in self.movies_data.columns:
                self.movies_data['combined_features'] = self.movies_data.apply(
                    lambda x: f"{x['title']} {x['genres'].replace('|', ' ')}", 
                    axis=1
                )
            else:
                print("Warning: 'genres' column not found. Using only movie titles for recommendations.")
                self.movies_data['combined_features'] = self.movies_data['title']
                
        except Exception as e:
            raise Exception(f"Error loading dataset: {str(e)}")
        
    def create_similarity_matrix(self):
        """Create TF-IDF matrix and calculate similarity scores"""
        print("Creating similarity matrix...")
        tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = tfidf.fit_transform(self.movies_data['combined_features'].fillna(''))
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        print("Similarity matrix created successfully!")
        
    def get_recommendations(self, movie_title, n_recommendations=5):
        """Get movie recommendations based on movie title"""
        # Find the movie index
        try:
            movie_idx = self.movies_data[self.movies_data['title'].str.lower() == movie_title.lower()].index[0]
        except IndexError:
            return []
        
        # Get similarity scores for the movie
        similarity_scores = list(enumerate(self.similarity_matrix[movie_idx]))
        # Sort movies based on similarity scores
        similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        # Get top N similar movies
        similar_movies = similarity_scores[1:n_recommendations+1]
        
        recommendations = []
        for movie in similar_movies:
            movie_idx = movie[0]
            movie_data = {
                'title': self.movies_data.iloc[movie_idx]['title'],
                'similarity_score': movie[1]
            }
            
            # Add genres if available
            if 'genres' in self.movies_data.columns:
                movie_data['genres'] = self.movies_data.iloc[movie_idx]['genres'].replace('|', ', ')
            else:
                movie_data['genres'] = 'N/A'
            
            recommendations.append(movie_data)
        
        return recommendations
    
    def get_all_movies(self):
        """Return list of all movie titles"""
        return self.movies_data['title'].tolist()

# Initialize the recommender
def init_recommender():
    global recommender
    recommender = MovieRecommender()
    recommender.load_data()
    recommender.create_similarity_matrix()

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', movies=recommender.get_all_movies())

@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    if request.method == 'POST':
        movie_title = request.form.get('movie_title')
        if not movie_title:
            return render_template('index.html', error="Please enter a movie title", movies=recommender.get_all_movies())
        
        recommendations = recommender.get_recommendations(movie_title)
        if not recommendations:
            return render_template('index.html', 
                                error=f"Movie '{movie_title}' not found", 
                                movies=recommender.get_all_movies())
        
        return render_template('index.html', 
                            recommendations=recommendations, 
                            movies=recommender.get_all_movies())
    
    # If it's a GET request, redirect to the home page
    return redirect(url_for('index'))

if __name__ == '__main__':
    init_recommender()
    app.run(debug=True) 