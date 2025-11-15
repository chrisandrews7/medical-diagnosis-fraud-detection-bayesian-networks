import logging
import pandas as pd
from src.discrete_bayesian_network import DiscreteBayesianNetwork

if __name__ == "__main__":
    data = pd.read_csv("datasets/heart.csv")
    logging.info("Importing %d records", len(data))

    clean_data = data.dropna()
    logging.info("Dropped %d empty frames", len(data) - len(clean_data))

    total_splits = 5
    # This configuration is the best with this dataset
    network = DiscreteBayesianNetwork(
        data=clean_data,
        structure_learning_method="hc",
        structure_score_type="k2",
        parameter_learning_method="ml",
        total_bins=4,
        debug=False,
    )

    queries = [
        {"query": "target", "evidence": {"sex": 1, "trestbps": 125, "restecg": 1}},
        {"query": "target", "evidence": {"age": 55, "sex": 0, "exang": 0, "chol": 300}},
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
