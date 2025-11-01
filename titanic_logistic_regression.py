# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# URL of the Titanic dataset
url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'

# Download the dataset
titanic_df = pd.read_csv(url)

# --- Visualizations ---

# Create a copy for visualizations so the original dataframe is not modified
viz_df = titanic_df.copy()

# 1. Count of survivors
sns.countplot(x='Survived', data=viz_df)
plt.title('Count of Survivors')
plt.savefig('survival_count.png')
plt.clf() # Clear the figure for the next plot

# 2. Survival by Sex
sns.countplot(x='Survived', hue='Sex', data=viz_df)
plt.title('Survival by Sex')
plt.savefig('survival_by_sex.png')
plt.clf()

# 3. Survival by Passenger Class
sns.countplot(x='Survived', hue='Pclass', data=viz_df)
plt.title('Survival by Passenger Class')
plt.savefig('survival_by_pclass.png')
plt.clf()

# 4. Histogram of passenger ages
viz_df['Age'].hist(bins=30)
plt.title('Distribution of Passenger Ages')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.savefig('age_distribution.png')
plt.clf()

# --- Exploratory Data Analysis (EDA) and Preprocessing ---

# Drop rows with missing 'Age' and 'Embarked' values for simplicity
titanic_df.dropna(subset=['Age', 'Embarked'], inplace=True)

# Drop columns that are not useful for prediction
titanic_df.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

# Convert categorical variables into dummy/indicator variables
sex = pd.get_dummies(titanic_df['Sex'], drop_first=True)
embark = pd.get_dummies(titanic_df['Embarked'], drop_first=True)

# Concatenate the new dummy variables with the original dataframe
titanic_df = pd.concat([titanic_df, sex, embark], axis=1)

# Drop the original categorical columns
titanic_df.drop(['Sex', 'Embarked'], axis=1, inplace=True)

# --- Model Training ---

# Define features (X) and target (y)
X = titanic_df.drop('Survived', axis=1)
y = titanic_df['Survived']

# Split the data into training and testing sets (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Create a logistic regression model
logmodel = LogisticRegression(max_iter=1000) # Increased max_iter for convergence

# Train the model on the training data
logmodel.fit(X_train, y_train)

# --- Model Evaluation ---

# Make predictions on the test data
predictions = logmodel.predict(X_test)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, predictions)
print(f'Accuracy: {accuracy:.2f}')

# Display the confusion matrix
cm = confusion_matrix(y_test, predictions)
print('\nConfusion Matrix:')
print(cm)
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix.png')
plt.clf()

# Display the classification report
print('\nClassification Report:')
print(classification_report(y_test, predictions))
