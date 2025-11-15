import logging
import pandas as pd
from scripts.evaluate import evaluate

if __name__ == "__main__":
    evaluation_combinations = [
        # Hill Climbing
        {
            "structure_learning_method": "hc",
            "structure_score_type": "aic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "hc",
            "structure_score_type": "bic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "hc",
            "structure_score_type": "bds",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "hc",
            "structure_score_type": "k2",
            "parameter_learning_method": "ml",
        },
        # Tree-Augmented Naive Bayes
        {
            "structure_learning_method": "tan",
            "structure_score_type": "aic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "tan",
            "structure_score_type": "bic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "tan",
            "structure_score_type": "bds",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "tan",
            "structure_score_type": "k2",
            "parameter_learning_method": "ml",
        },
        # Naive Bayes
        {
            "structure_learning_method": "nb",
            "structure_score_type": "aic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "nb",
            "structure_score_type": "bic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "nb",
            "structure_score_type": "bds",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "nb",
            "structure_score_type": "k2",
            "parameter_learning_method": "ml",
        },
        # Chow-Liu
        {
            "structure_learning_method": "cl",
            "structure_score_type": "aic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "cl",
            "structure_score_type": "bic",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "cl",
            "structure_score_type": "bds",
            "parameter_learning_method": "ml",
        },
        {
            "structure_learning_method": "cl",
            "structure_score_type": "k2",
            "parameter_learning_method": "ml",
        },
        # Constraint Search - SLOW
        {
            "structure_learning_method": "pc",
            "structure_score_type": "",
            "parameter_learning_method": "ml",
        },
    ]

    data = pd.read_csv("datasets/heart.csv")
    logging.info("Importing %d records", len(data))

    data = data.dropna()
    logging.info("Dropped empty rows")

    evaluate(
        data=data,
        title="heart",
        combinations=evaluation_combinations,
        target_variable="target",
        total_splits=5,
        total_bins=4,
    )
    logging.info("Finished evaluation")
