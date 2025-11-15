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
            "structure_learning_method": "cs",
            "structure_score_type": "",
            "parameter_learning_method": "ml",
        },
    ]

    data = pd.read_csv("datasets/fraud.csv")
    logging.info("Importing %d records", len(data))

    # Drop columns that will provide little predictive value
    columns_to_drop = ["Transaction_ID", "Timestamp", "User_ID"]
    clean_data = data.drop(columns=columns_to_drop).dropna()
    logging.info("Dropped %s columns", columns_to_drop)

    evaluate(
        data=clean_data,
        title="fraud",
        combinations=evaluation_combinations,
        target_variable="Fraud_Label",
        total_splits=5,
        total_bins=6,
    )
    logging.info("Finished evaluation")
