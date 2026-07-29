import os
import json
import random
import pickle
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTENTS_PATH = os.path.join(BASE_DIR, "data", "intents.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "chatbot_model.pkl")
WORDS_PATH = os.path.join(MODELS_DIR, "words.pkl")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.pkl")

class BloodDonationChatbot:
    def __init__(self):
        self.load_artifacts()

    def load_artifacts(self):
        if not os.path.exists(MODEL_PATH) or not os.path.exists(WORDS_PATH) or not os.path.exists(CLASSES_PATH):
            raise FileNotFoundError("Chatbot artifacts missing in models/ directory. Run train_chatbot.py first.")

        with open(INTENTS_PATH, "r", encoding="utf-8") as f:
            self.intents = json.load(f)

        with open(MODEL_PATH, "rb") as f:
            self.model = pickle.load(f)

        with open(WORDS_PATH, "rb") as f:
            self.words = pickle.load(f)

        with open(CLASSES_PATH, "rb") as f:
            self.classes = pickle.load(f)

    def clean_up_sentence(self, sentence):
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        return sentence_words

    def bag_of_words(self, sentence):
        sentence_words = self.clean_up_sentence(sentence)
        bag = [0] * len(self.words)
        for s in sentence_words:
            for i, w in enumerate(self.words):
                if w == s:
                    bag[i] = 1
        return np.array(bag)

    def predict_class(self, sentence, threshold=0.35):
        bow = self.bag_of_words(sentence)
        if not np.any(bow):
            return [{"intent": "fallback", "probability": "0.0"}]

        # Predict probability using neural network
        probs = self.model.predict_proba([bow])[0]
        results = [[i, r] for i, r in enumerate(probs) if r > threshold]

        # Sort by strength of probability
        results.sort(key=lambda x: x[1], reverse=True)
        return_list = []
        for r in results:
            return_list.append({"intent": self.classes[r[0]], "probability": str(r[1])})

        if not return_list:
            return [{"intent": "fallback", "probability": "0.0"}]

        return return_list

    def get_response(self, sentence):
        intent_preds = self.predict_class(sentence)
        tag = intent_preds[0]['intent']
        confidence = float(intent_preds[0]['probability'])

        # Handle low confidence queries
        if confidence < 0.40 or tag == "fallback":
            for i in self.intents['intents']:
                if i['tag'] == 'fallback':
                    return random.choice(i['responses']), 'fallback', confidence, False

        is_prediction_prompt = (tag == "donor_prediction_prompt")

        for i in self.intents['intents']:
            if i['tag'] == tag:
                result = random.choice(i['responses'])
                return result, tag, confidence, is_prediction_prompt

        return "I'm not sure how to answer that yet, but feel free to ask about blood donation eligibility!", "fallback", 0.0, False

if __name__ == "__main__":
    bot = BloodDonationChatbot()
    test_queries = [
        "Hi there",
        "Am I eligible to donate blood?",
        "How often can I donate?",
        "Will I be eligible to donate blood again?",
        "Where can I donate blood?"
    ]
    for q in test_queries:
        res, tag, conf, is_pred = bot.get_response(q)
        print(f"Q: '{q}' | Intent: {tag} ({conf*100:.1f}%) | IsPred: {is_pred}")
        print(f"A: {res}\n")
