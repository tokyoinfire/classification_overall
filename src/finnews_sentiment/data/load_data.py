import argparse
from pathlib import Path
from typing import Optional

import pandas as pd


LABELS = ["negative", "neutral", "positive"]
ALIASES = {"headline": "text", "label": "sentiment"}


def load_raw_news(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, header=None, encoding="utf-8-sig", dtype=str)
    except UnicodeDecodeError:
        df = pd.read_csv(path, header=None, encoding="latin-1", dtype=str)
    header = df.iloc[0].fillna("").str.strip().str.lower().tolist()
    if {"sentiment", "label"}.intersection(header) and {"text", "headline"}.intersection(header):
        df = df.iloc[1:].copy()
        df.columns = header
        for alias, name in ALIASES.items():
            if name not in df:
                df.rename(columns={alias: name}, inplace=True)
    elif df.shape[1] == 2:
        df.columns = ["sentiment", "text"]
    else:
        raise ValueError("CSV должен содержать колонки text и sentiment.")
    return df.reset_index(drop=True)


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "sentiment"]).copy()
    labels = df["sentiment"].astype(str).str.strip().str.lower()
    df["sentiment"] = labels.replace(dict(zip(["0", "1", "2"], LABELS)))
    unknown = set(df["sentiment"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Неизвестные классы: {sorted(unknown)}")
    return df[df["text"].str.strip().ne("")].drop_duplicates()


def save_processed(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def main(input_path: str, output_path: str, sample: Optional[int] = None) -> None:
    input_p = Path(input_path)
    output_p = Path(output_path)

    df = load_raw_news(input_p)
    if sample is not None and sample > 0:
        df = df.sample(n=sample, random_state=42)
    df = basic_cleaning(df)
    save_processed(df, output_p)
    print(f"Сохранён обработанный датасет: {output_p} (shape={df.shape})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Базовая загрузка и очистка новостей.")
    parser.add_argument("--input", type=str, required=True, help="Путь к исходному CSV с новостями.")
    parser.add_argument("--output", type=str, required=True, help="Путь для сохранения очищенного CSV.")
    parser.add_argument("--sample", type=int, default=None, help="Опционально: взять случайный сэмпл N строк.")
    args = parser.parse_args()

    main(args.input, args.output, sample=args.sample)
