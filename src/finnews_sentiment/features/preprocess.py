import html
import re

import pandas as pd


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    plain = re.sub(r"<[^>]+>", " ", html.unescape(text))
    return " ".join(plain.lower().split())


def clean_news_data(df, text_col="text"):
    return df.assign(text_clean=df[text_col].map(preprocess_text))


def add_basic_features(df, text_col="text_clean"):
    text = df[text_col]
    return df.assign(
        word_count_clean=text.str.split().str.len(),
        char_count=text.str.len(),
        dollar_count=text.str.count(r"\$"),
        text_len_words=text.str.split().str.len(),
        ticker_count=df["text"].str.count(r"\b[A-Z]{2,6}\b"),
        number_count=df["text"].str.count(r"\d+(?:\.\d+)?"),
    )
