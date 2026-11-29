"""Word-level tokenizer shared by the EDA and the word-based models."""
import re

# lower-cased words (keeping internal apostrophes, e.g. "company's"),
# numbers such as 12.5 or 1,500, and percent signs.
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*|%")


def tokenize(text):
    return _TOKEN.findall(text.lower())
