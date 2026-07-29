import os
import json
import random
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report

# Initialize Lemmatizer
lemmatizer = WordNetLemmatizer()

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "data", "intents.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "chatbot_model.pkl")
WORDS_PATH = os.path.join(MODELS_DIR, "words.pkl")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.pkl")

def train_chatbot():
    print("--- Training Intent-based NLP Chatbot Model ---")
    
    # 1. Load Intents
    with open(INTENTS_PATH, "r", encoding="utf-8") as file:
        intents = json.load(file)

    words = []
    classes = []
    documents = []
    ignore_words = ['?', '!', '.', ',']

    # 2. Tokenize and Preprocess Patterns
    for intent in intents['intents']:
        for pattern in intent['patterns']:
            # Tokenize each word
            w = nltk.word_tokenize(pattern)
            words.extend(w)
            # Add to documents in our corpus
            documents.append((w, intent['tag']))
            # Add tag to our classes list
            if intent['tag'] not in classes:
                classes.append(intent['tag'])

    # 3. Lemmatize, lower, and remove duplicates
    words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_words]
    words = sorted(list(set(words)))
    classes = sorted(list(set(classes)))

    print(f"Total Unique Lemmatized Words: {len(words)}")
    print(f"Total Classes (Intents): {len(classes)}")
    print(f"Total Training Patterns (Documents): {len(documents)}")

    # 4. Create Bag-of-Words Training Data
    training = []
    output_empty = [0] * len(classes)

    for doc in documents:
        bag = []
        pattern_words = doc[0]
        # Lemmatize each word
        pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]
        
        # Create bag of words array
        for w in words:
            bag.append(1 if w in pattern_words else 0)
        
        # Output is a '0' for each tag and '1' for current tag
        output_row = list(output_empty)
        output_row[classes.index(doc[1])] = 1
        
        training.append([bag, output_row])

    # Shuffle training data and convert to numpy arrays
    random.shuffle(training)
    
    X_train = np.array([item[0] for item in training])
    y_train = np.array([np.argmax(item[1]) for item in training])

    print(f"X_train Shape: {X_train.shape}")
    print(f"y_train Shape: {y_train.shape}")

    # 5. Build & Train Deep Learning Neural Network Model (Dense layers + Dropout + Softmax)
    # MLPClassifier with 2 hidden layers (128, 64 neurons), early stopping, Adam optimizer
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        alpha=0.001,             # L2 Dropout/Regularization parameter
        batch_size=16,
        learning_rate_init=0.01,
        max_iter=500,
        random_state=42,
        early_stopping=False
    )

    print("Fitting Neural Network Model on Intent Corpus...")
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    print(f"Training Accuracy: {train_acc * 100:.2f}%")

    # 6. Save Model, Words, and Classes
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)

    with open(WORDS_PATH, 'wb') as f:
        pickle.dump(words, f)

    with open(CLASSES_PATH, 'wb') as f:
        pickle.dump(classes, f)

    print(f"Successfully saved chatbot model to: {MODEL_PATH}")
    print(f"Successfully saved words vocabulary to: {WORDS_PATH}")
    print(f"Successfully saved intent classes to: {CLASSES_PATH}")
    return model, words, classes

if __name__ == "__main__":
    train_chatbot()
