import logging
import pandas as pd
from src.discrete_bayesian_network import DiscreteBayesianNetwork

if __name__ == "__main__":
    data = pd.read_csv("datasets/fraud.csv")
    logging.info("Importing %d records", len(data))

    # Drop columns that will provide little predictive value
    columns_to_drop = ["Transaction_ID", "Timestamp", "User_ID"]
    clean_data = data.drop(columns=columns_to_drop).dropna()
    logging.info("Dropped %s columns", columns_to_drop)

    total_splits = 5
    # This configuration is the best with this dataset
    network = DiscreteBayesianNetwork(
        data=clean_data,
        structure_learning_method="cs",
        structure_score_type="",
        parameter_learning_method="ml",
        total_bins=6,
        debug=False,
    )

    queries = [
        {
            "query": "Fraud_Label",
            "evidence": {"Risk_Score": 0.9, "Card_Age": 120},
        },
        {
            "query": "Fraud_Label",
            "evidence": {
                "Failed_Transaction_Count_7d": 1,
                "Transaction_Distance": 0.15,
                "Authenication_Method": "OTP",
            },
        },
    ]

    for query in queries:
        logging.info("\n")
        logging.info(
            "Probability P(%s|%s)",
            query["query"],
            ",".join(f"{key}={value}" for key, value in query["evidence"].items()),
        )

        probability = network.query(total_splits, query["query"], query["evidence"])
        logging.info(
            "%s",
            probability.to_markdown(),
        )
