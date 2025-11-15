import logging
import csv
import os
import pandas as pd
from src.discrete_bayesian_network import DiscreteBayesianNetwork


def evaluate(
    title: str,
    data: pd.DataFrame,
    combinations: list[dict],
    target_variable: str,
    total_splits: int,
    total_bins: int,
):
    folder = f"results/{title}/{total_bins}_bins"
    evaluation_output_path = f"{folder}/evaluation.csv"

    for combination in combinations:
        network = DiscreteBayesianNetwork(
            data=data,
            structure_learning_method=combination["structure_learning_method"],
            structure_score_type=combination["structure_score_type"],
            parameter_learning_method=combination["parameter_learning_method"],
            total_bins=total_bins,
            debug=False,
        )
        logging.info("\n")
        logging.info(
            "Running model with %s(%s) - %s with %s splits against %s",
            combination["structure_learning_method"],
            combination["structure_score_type"],
            combination["parameter_learning_method"],
            total_splits,
            title,
        )
        models = network.evaluate(total_splits, target_variable)

        for i, model in enumerate(models):
            id = i + 1

            path = f"{folder}/structures/{combination["structure_learning_method"]}/{combination["structure_score_type"]}/split-{id}"
            model.save_structure(
                title=f"{combination["structure_learning_method"]} ({combination["structure_score_type"]})",
                path=path,
            )
            logging.info("Saved structure to %s", path)

        average_evaluation = models.average_evaluation()

        logging.info("Balanced Accuracy - %.4f", average_evaluation.balanced_accuracy)
        logging.info("F1 - %.4f", average_evaluation.f1)
        logging.info("Area Under Curve - %.4f", average_evaluation.area_under_curve)
        logging.info("Brier Score Loss - %.4f", average_evaluation.brier_score)
        logging.info("KL Divergence - %.4f", average_evaluation.kl_divergence)
        logging.info(
            "Expected Calibration Error - %.4f",
            average_evaluation.expected_calibration_error,
        )
        logging.info("Log Loss - %.4f", average_evaluation.log_loss)
        logging.info(
            "Structure Learning Time - %.4fs",
            average_evaluation.structure_learning_time,
        )
        logging.info(
            "Parameter Learning Time - %.4fs",
            average_evaluation.parameter_learning_time,
        )
        logging.info("Inference Time - %.4fs", average_evaluation.inference_time)

        metrics = dict(
            structure_learning_method=combination["structure_learning_method"],
            structure_score_type=combination["structure_score_type"],
            parameter_learning_method=combination["parameter_learning_method"],
            **average_evaluation.to_dict(),
        )

        file_exists = os.path.isfile(evaluation_output_path)

        with open(evaluation_output_path, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=metrics.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(metrics)
            logging.info("Evaluation saved to %s", evaluation_output_path)
