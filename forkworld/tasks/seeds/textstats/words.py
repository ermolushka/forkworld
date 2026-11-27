PUNCTUATION = ".,;:!?\"'()"
STOPWORDS = {"the", "a", "an", "and", "or", "of", "to"}


def split_words(text):
    words = []
    for raw in text.split():
        word = raw.strip(PUNCTUATION).lower()
        if word:
            words.append(word)
    return words


def content_words(text):
    return [word for word in split_words(text) if word not in STOPWORDS]
