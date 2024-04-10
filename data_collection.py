import pandas as pd
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load the dataset
df = pd.read_csv("Top Indian Places to Visit.csv")
df.head()

# Define preprocessing functions
def clean_text(text):
    # Remove special characters and punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert text to lowercase
    text = text.lower()
    return text

import nltk
nltk.download('punkt')
nltk.data.path.append("/path/to/nltk_data")
from nltk.tokenize import word_tokenize

def tokenize_text(text):
    # Tokenize text into words
    tokens = word_tokenize(text)
    return tokens

nltk.download('stopwords')
from nltk.corpus import stopwords
def remove_stopwords(tokens):
    # Load English stopwords
    stop_words = set(stopwords.words('english'))
    # Remove stopwords from tokens
    filtered_tokens = [token for token in tokens if token not in stop_words]
    return filtered_tokens

nltk.download('wordnet')
from nltk.stem import WordNetLemmatizer
def lemmatize_tokens(tokens):
    # Initialize WordNet lemmatizer
    lemmatizer = WordNetLemmatizer()
    # Lemmatize tokens
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return lemmatized_tokens

def preprocess_text(text):
    # Clean the text
    cleaned_text = clean_text(text)
    # Tokenize the cleaned text
    tokens = tokenize_text(cleaned_text)
    # Remove stopwords from tokens
    filtered_tokens = remove_stopwords(tokens)
    # Lemmatize tokens
    lemmatized_tokens = lemmatize_tokens(filtered_tokens)
    # Join tokens back into a string
    preprocessed_text = ' '.join(lemmatized_tokens)
    return preprocessed_text

# Preprocess text data from the dataset
preprocessed_texts = []
for index, row in df.iterrows():
    place_name = row['Name']
    description = row['Type']
    # Combine place name and description for preprocessing
    combined_text = place_name + ' ' + description
    preprocessed_text = preprocess_text(combined_text)
    preprocessed_texts.append(preprocessed_text)

# Add preprocessed text to DataFrame
df['Preprocessed Text'] = preprocessed_texts

# Save preprocessed data to a new CSV file
df.to_csv("Preprocessed_Places_Data.csv", index=False)



from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

preprocessed_data = pd.read_csv("Preprocessed_Places_Data.csv")
print(preprocessed_data.columns)
print(type(preprocessed_data))
# Split data into input (X) and output (y)
X = preprocessed_data['Preprocessed Text']
y = preprocessed_data['Name']  # Assuming 'Category' is the label column

# Split data into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature extraction (TF-IDF)
vectorizer = TfidfVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train)
X_val_vectorized = vectorizer.transform(X_val)

# Train the model (Logistic Regression)
model = LogisticRegression()
model.fit(X_train_vectorized, y_train)

# Predict on validation set
y_pred = model.predict(X_val_vectorized)

# Calculate accuracy
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy:", accuracy)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Feature extraction (TF-IDF)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5)
X_train_vectorized = vectorizer.fit_transform(X_train)
X_val_vectorized = vectorizer.transform(X_val)

# Train the model (Random Forest)
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train_vectorized, y_train)

# Predict on validation set
y_pred = model.predict(X_val_vectorized)

# Calculate accuracy
accuracy = accuracy_score(y_val, y_pred)
print("Validation Accuracy:", accuracy)


from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

# Define the parameter grid for grid search
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10],
    # Add more parameters as needed
}

# Create a Random Forest classifier
rf_clf = RandomForestClassifier(random_state=42)

# Perform grid search
grid_search = GridSearchCV(rf_clf, param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train_vectorized, y_train)

# Get the best parameters and best score
best_params = grid_search.best_params_
best_score = grid_search.best_score_

print("Best Parameters:", best_params)
print("Best Score:", best_score)


from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer

# Assuming X_train_vectorized and y_train are properly preprocessed and prepared

# Define the SVM classifier
svm_classifier = SVC()

# Define hyperparameters to tune and their respective value ranges
param_grid = {
    'C': [0.1, 1, 10, 100],            # Regularization parameter
    'gamma': [1, 0.1, 0.01, 0.001],    # Kernel coefficient
    'kernel': ['linear', 'rbf']        # Kernel type
}

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Vectorize the training data
X_train_vectorized = vectorizer.fit_transform(X_train)

# Initialize GridSearchCV
grid_search = GridSearchCV(estimator=svm_classifier, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)

# Fit the GridSearchCV object to the training data
grid_search.fit(X_train_vectorized, y_train)

# View the best parameters found by GridSearchCV
print("Best Parameters:", grid_search.best_params_)

# Optionally, you can also access the best estimator directly
best_classifier = grid_search.best_estimator_

# Now, you can use the best_classifier for predictions or further evaluation
