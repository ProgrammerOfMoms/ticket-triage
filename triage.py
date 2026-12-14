"""Train a small support ticket classifier and inspect its decisions."""
import argparse
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).parent / "data"


def read_tickets(path):
    texts, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"text", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} needs text and label columns")
        for row in reader:
            text = (row["text"] or "").strip()
            label = (row["label"] or "").strip()
            if not text or not label:
                raise ValueError(f"empty field in {path} at line {reader.line_num}")
            texts.append(text)
            labels.append(label)
    if not texts:
        raise ValueError(f"no tickets in {path}")
    return texts, labels


def train(texts, labels):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=500),
    ).fit(texts, labels)


def suggest(model, text, threshold):
    vectorizer, classifier = model[0], model[1]
    features = vectorizer.transform([text])
    if not features.nnz:
        return None, []
    scores = classifier.predict_proba(features)[0]
    ranking = sorted(zip(classifier.classes_, scores), key=lambda item: -item[1])
    label, score = ranking[0]
    return (label if score >= threshold else None), ranking


def evaluate(model, training, test, labels, threshold):
    known = {text.casefold() for text in training}
    if any(text.casefold() in known for text in test):
        raise ValueError("the test split contains a training ticket")
    classes = model.classes_
    if set(labels) - set(classes):
        raise ValueError("test labels must appear in training")
    predictions = model.predict(test)
    print("Top choice before review filtering")
    print(classification_report(labels, predictions, labels=classes, zero_division=0))
    print("Rows = true, columns = predicted:", " / ".join(classes))
    print(confusion_matrix(labels, predictions, labels=classes))
    for text, expected, actual in zip(test, labels, predictions):
        if expected != actual:
            print(f"{expected} -> {actual}: {text}")
    routes = [suggest(model, text, threshold)[0] for text in test]
    routed = sum(route is not None for route in routes)
    correct = sum(route == label for route, label in zip(routes, labels))
    print(f"Threshold {threshold:g} | routed {routed}/{len(test)} | "
          f"correct {correct} | manual review {len(test) - routed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DATA / "train.csv")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("text")
    check = commands.add_parser("evaluate")
    check.add_argument("--test", type=Path, default=DATA / "test.csv")
    for command in (predict, check):
        command.add_argument("--threshold", type=float, default=0.43)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    try:
        texts, labels = read_tickets(args.train)
        model = train(texts, labels)
        if args.command == "evaluate":
            evaluate(model, texts, *read_tickets(args.test), args.threshold)
            return
        label, ranking = suggest(model, args.text, args.threshold)
        print("Route:", label or "manual review")
        if not ranking:
            print("No matching vocabulary")
        for name, score in ranking:
            print(f"  {name:<12} {score:.3f}")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
