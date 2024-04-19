import pandas as pd
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the dataset
data = pd.read_csv("Top Indian Places to Visit.csv")

# Data cleaning
data.dropna(inplace=True)  # Drop rows with missing values
data['Name'] = data['Name'].str.lower()  # Convert names to lowercase for consistency

# Feature extraction
# Extract location features
data['Location'] = data['Zone'] + ', ' + data['State'] + ', ' + data['City']
data.drop(['Zone', 'State', 'City'], axis=1, inplace=True)

# One-hot encode establishment type
establishment_dummies = pd.get_dummies(data['Type'], prefix='Type')
data = pd.concat([data, establishment_dummies], axis=1)
data.drop('Type', axis=1, inplace=True)

# Data transformation
# Convert time-related features to appropriate formats
data['Establishment Year'] = pd.to_datetime(data['Establishment Year'], format='%Y').dt.year
data['Best Time to visit'] = pd.to_datetime(data['Best Time to visit'], format='%H:%M').dt.time

# Encode binary variables
data['DSLR Allowed'] = data['DSLR Allowed'].map({'Yes': 1, 'No': 0})

# Text preprocessing
def preprocess_text(text):
    # Remove special characters and punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert text to lowercase
    text = text.lower()
    # Tokenize text into words
    tokens = word_tokenize(text)
    # Load English stopwords
    stop_words = set(stopwords.words('english'))
    # Remove stopwords from tokens
    filtered_tokens = [token for token in tokens if token not in stop_words]
    # Initialize WordNet lemmatizer
    lemmatizer = WordNetLemmatizer()
    # Lemmatize tokens
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in filtered_tokens]
    # Join tokens back into a string
    preprocessed_text = ' '.join(lemmatized_tokens)
    return preprocessed_text

# Preprocess text data
data['Preprocessed Text'] = data.apply(lambda row: preprocess_text(row['Name'] + ' ' + row['Significance']), axis=1)

# Save the processed dataset
data.to_csv("processed_travel_dataset.csv", index=False)
