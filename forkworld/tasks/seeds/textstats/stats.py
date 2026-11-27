from words import content_words, split_words


def frequencies(text):
    counts = {}
    for word in content_words(text):
        counts[word] = counts.get(word, 0) + 1
    return counts


def most_common(text, count=2):
    counts = frequencies(text)
    return sorted(counts, key=lambda word: (-counts[word], word))[:count]


def average_length(text):
    words = split_words(text)
    if not words:
        return 0.0
    return sum(len(word) for word in words) / len(words)


def longest(text):
    return max(split_words(text), key=len, default="")
