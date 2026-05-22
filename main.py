import pandas as pd
import spacy

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Ask user choice
choice = input("Choose input type:\n1. Use dataset sentence\n2. Enter custom sentence\nEnter 1 or 2: ")

if choice == "2":
    # 👉 User input mode
    text = input("\nEnter your sentence: ")
else:
    # 👉 Dataset mode (default)
    df = pd.read_csv("NER dataset.csv", encoding="latin1")
    df = df.ffill()

    # Group into sentences
    grouped = df.groupby("Sentence #")

    sentences = []
    for sentence, group in grouped:
        words = list(group["Word"])
        sentences.append(" ".join(words))

    text = sentences[0]

print("\nSample Sentence:\n", text)

# Apply NER
doc = nlp(text)

print("\nEntities Found:")
for ent in doc.ents:
    print(ent.text, "->", ent.label_)

# Visualization
from spacy import displacy
displacy.serve(doc, style="ent")