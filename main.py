import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from finnews_sentiment.models.predict import load_model, predict_for_file, predict_sentiment

DEMO = [
    "Operating profit doubled as demand for the new products increased.",
    "The company reported a wider loss and falling sales.",
    "The annual general meeting will take place in Helsinki in March.",
    "Revenue rose despite higher raw material costs.",
]


def main():
    parser = argparse.ArgumentParser(description="Тональность финансовых новостей")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--input", default=ROOT / "src/finnews_sentiment/data/all-data.csv")
    train.add_argument("--output", default=ROOT / "reports")
    for name in ("predict", "demo", "predict-file"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--model", default=ROOT / "reports/best_model.joblib")
        if name == "predict":
            cmd.add_argument("texts", nargs="+")
        elif name == "predict-file":
            cmd.add_argument("--input", required=True)
            cmd.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "train":
        from finnews_sentiment.models.workflow import train
        train(args.input, args.output)
    elif args.command == "predict-file":
        predict_for_file(args.model, args.input, args.output)
    else:
        model, _ = load_model(args.model)
        texts = DEMO if args.command == "demo" else args.texts
        for text, label in zip(texts, predict_sentiment(texts, model)):
            print(f"{label}\t{text}")


if __name__ == "__main__":
    main()
