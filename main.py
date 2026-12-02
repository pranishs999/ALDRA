#!/usr/bin/env python3
# ============================================================
# ALDRA command-line entry point
# ============================================================

import argparse
import json

from train import train_models
from evaluate import evaluate_models
from predict import predict_domain


def main():
    parser = argparse.ArgumentParser(
        description=(
            "ALDRA: Adaptive Language Domain Recognition Architecture"
        )
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser(
        "train",
        help="Prepare data and train both models.",
    )
    subparsers.add_parser(
        "evaluate",
        help="Evaluate trained models on the held-out test split.",
    )

    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict the domain of one query.",
    )
    predict_parser.add_argument("query")
    predict_parser.add_argument(
        "--model",
        choices=["mlp", "logistic_regression"],
        default="mlp",
    )

    subparsers.add_parser(
        "all",
        help="Train both models, then evaluate on the test split.",
    )

    args = parser.parse_args()

    if args.command == "train":
        train_models()

    elif args.command == "evaluate":
        evaluate_models()

    elif args.command == "predict":
        result = predict_domain(args.query, args.model)
        print(json.dumps(result, indent=4, ensure_ascii=False))

    elif args.command == "all":
        training_summary = train_models()
        evaluation_summary = evaluate_models()
        print("\nALDRA pipeline summary:")
        print(json.dumps({
            "training": training_summary,
            "evaluation": evaluation_summary,
        }, indent=4))


if __name__ == "__main__":
    main()
