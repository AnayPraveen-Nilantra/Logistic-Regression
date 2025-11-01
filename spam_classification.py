# Import necessary libraries
import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from nltk.corpus import stopwords
import nltk

# Download stopwords
nltk.download('stopwords')

# --- Data Loading and Preprocessing ---

# URL of the dataset
url = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv'

# Load the dataset
spam_df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

# Function to preprocess text
def text_process(mess):
    """
    Takes in a string of text, then performs the following:
    1. Remove all punctuation
    2. Remove all stopwords
    3. Returns a list of the cleaned text
    """
    # Check characters to see if they are in punctuation
    nopunc = [char for char in mess if char not in string.punctuation]

    # Join the characters again to form the string.
    nopunc = ''.join(nopunc)
    
    # Now just remove any stopwords
    return [word for word in nopunc.split() if word.lower() not in stopwords.words('english')]

# Apply the text processing function
spam_df['message'] = spam_df['message'].apply(text_process)

# Convert the list of words back into a string
spam_df['message'] = spam_df['message'].apply(lambda x: ' '.join(x))

# --- Model Training ---

# Define features (X) and target (y)
X = spam_df['message']
y = spam_df['label']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create a TfidfVectorizer
tfidf_vectorizer = TfidfVectorizer()

# Fit and transform the training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform the test data
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Create a Multinomial Naive Bayes model
nb_model = MultinomialNB()

# Train the model
nb_model.fit(X_train_tfidf, y_train)

# --- Model Evaluation ---

# Make predictions on the test data
predictions = nb_model.predict(X_test_tfidf)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, predictions)
print(f'Accuracy: {accuracy:.2f}')

# Display the confusion matrix
print('\nConfusion Matrix:')
print(confusion_matrix(y_test, predictions))

# Display the classification report
print('\nClassification Report:')
print(classification_report(y_test, predictions))
