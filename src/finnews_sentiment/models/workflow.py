from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from finnews_sentiment.data.load_data import LABELS, basic_cleaning, load_raw_news
from finnews_sentiment.features.preprocess import add_basic_features, clean_news_data, preprocess_text
from finnews_sentiment.models.train_model import build_baseline_pipeline


def save_plot(ax, path):
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=140)
    plt.close(ax.figure)


def prepare(raw, output):
    df = add_basic_features(clean_news_data(basic_cleaning(raw)))
    df = df[df.text_clean.str.contains(r"\w")]
    # Одинаковая новость не должна оказаться по обе стороны разбиения.
    ambiguous = df.groupby("text_clean").sentiment.transform("nunique") > 1
    df = df[~ambiguous].drop_duplicates("text_clean").copy()
    df["text_length"] = df.text.str.len()
    df["word_count"] = df.text.str.split().str.len()
    df["label"] = df.sentiment.map({s: i for i, s in enumerate(LABELS)})
    counts = df.sentiment.value_counts()
    examples = df.groupby("sentiment").head(2)[["sentiment", "text", "text_clean"]]
    report = [
        f"Исходный размер {raw.shape}. После очистки {len(df)} строк.",
        str(raw.dtypes), "Пропуски\n" + str(raw.isna().sum()), raw.head().to_string(index=False),
        "Распределение классов\n" + str(counts),
        df[["text_length", "word_count", "char_count", "word_count_clean", "dollar_count"]].describe().to_string(),
        examples.to_string(index=False),
    ]
    (output / "eda.txt").write_text("\n\n".join(report), encoding="utf-8")
    ax = counts.plot.bar(rot=0, title="Распределение классов", ylabel="Новости")
    save_plot(ax, output / "sentiment_distribution.png")
    ax = df.text_length.plot.hist(bins=50, title="Длина новостей", xlabel="Символы", ylabel="Новости")
    save_plot(ax, output / "text_length_distribution.png")
    return df


def evaluate_errors(test, predictions, output):
    matrix = confusion_matrix(test.sentiment, predictions, labels=LABELS)
    display = ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(cmap="Blues")
    save_plot(display.ax_, output / "confusion_matrix.png")
    errors = test.assign(predicted=predictions)
    errors = errors[errors.sentiment != errors.predicted]
    lines = [classification_report(test.sentiment, predictions, labels=LABELS, zero_division=0),
             f"Ошибок {len(errors)} из {len(test)}."]
    for (actual, predicted), group in errors.groupby(["sentiment", "predicted"]):
        lines.append(f"\n{actual} → {predicted} ({len(group)})")
        lines.extend(group.text.head(4))
    (output / "error_analysis.txt").write_text("\n".join(lines), encoding="utf-8")


def train(input_path, output_path):
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=True)
    df = prepare(load_raw_news(input_path), output)
    train_set, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df.sentiment)
    baseline = build_baseline_pipeline().set_params(tfidf__preprocessor=preprocess_text, clf__n_jobs=None)
    svm = clone(baseline).set_params(clf=LinearSVC(class_weight="balanced", random_state=42))
    candidates = {
        "Baseline": baseline,
        "Word trigrams": clone(baseline).set_params(tfidf__ngram_range=(1, 3)),
        "Balanced LinearSVC": svm,
        "Character LinearSVC": clone(svm).set_params(tfidf__analyzer="char_wb", tfidf__ngram_range=(3, 5),
                                                     tfidf__max_features=40000, tfidf__sublinear_tf=True),
    }
    word_char = FeatureUnion([
        ("word", clone(svm.named_steps["tfidf"])),
        ("char", clone(candidates["Character LinearSVC"].named_steps["tfidf"])),
    ])
    candidates["Word + character LinearSVC"] = Pipeline([
        ("features", word_char), ("clf", clone(svm.named_steps["clf"])),
    ])
    folds = StratifiedKFold(3, shuffle=True, random_state=42)
    scores = {}
    for name, model in candidates.items():
        scores[name] = cross_val_score(model, train_set.text, train_set.sentiment,
                                       cv=folds, scoring="f1_macro").mean()
    winner = max(scores, key=scores.get)
    rows = []
    for name, model in candidates.items():
        model.fit(train_set.text, train_set.sentiment)
        predictions = model.predict(test.text)
        score = f1_score(test.sentiment, predictions, average="macro")
        if name == "Baseline":
            reference = score
            (output / "baseline_result.txt").write_text(
                f"Macro F1 {score:.4f}\n" + classification_report(test.sentiment, predictions, zero_division=0),
                encoding="utf-8")
        rows.append([name, scores[name], score, 100 * (score / reference - 1)])
        if name == winner:
            joblib.dump({"model": model, "meta": {"method": winner, "macro_f1": score}},
                        output / "best_model.joblib", compress=3)
            evaluate_errors(test, predictions, output)
    table = pd.DataFrame(rows, columns=["Method", "CV Macro F1", "Test Macro F1", "Test gain (%)"])
    result = table.to_string(index=False, float_format="{:.4f}".format)
    result += f"\n\nВыбран по CV: {winner}. Train {len(train_set)}, test {len(test)}."
    (output / "comparison.txt").write_text(result, encoding="utf-8")
    print(result)

