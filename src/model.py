from dataclasses import dataclass, fields
from statistics import mean
from typing import Callable
import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from src.evaluation import Evaluation


@dataclass
class EvaluatedModel:
    """
    Discrete Bayesian Network that has been evaluated
    """

    model: dict
    process_values_func: Callable[[pd.DataFrame], pd.DataFrame]
    evaluation: Evaluation

    def save_structure(self, title: str, path: str):
        """
        Save the network structure to a png
        Borrowed from workshop content
        """
        if self.model is None:
            return

        G = nx.DiGraph()
        G.add_edges_from(self.model["model_edges"])
        pos = nx.spring_layout(G)
        plt.figure(figsize=(8, 6))
        nx.draw(
            G,
            pos,
            with_labels=True,
            node_size=1000,
            node_color="lightblue",
            font_size=10,
            arrows=True,
        )

        # Create the path if it doesnt exist
        os.makedirs(os.path.dirname(path), exist_ok=True)

        plt.title(title)
        plt.savefig(path, dpi=300, bbox_inches="tight")


class EvaluatedModels(list[EvaluatedModel]):
    """
    List of models with evaluations
    """

    def average_evaluation(self) -> Evaluation:
        """
        Returns an average evaluation based on all model evaluations
        """
        if len(self) == 0:
            raise ValueError("No models found")

        evaluations = [model.evaluation for model in self]
        field_names = [field.name for field in fields(Evaluation)]

        average_evaluation = {}

        for name in field_names:
            values = [
                getattr(evaluation, name)
                for evaluation in evaluations
                if getattr(evaluation, name) is not None
            ]
            average_evaluation[name] = mean(values) if values else None

        average = Evaluation.__new__(Evaluation)
        for key, value in average_evaluation.items():
            setattr(average, key, value)

        return average

    def best_model(self) -> EvaluatedModel:
        """
        Returns the best model based on its balanced accuracy
        """
        if len(self) == 0:
            raise ValueError("No models found")

        return max(self, key=lambda m: m.evaluation.balanced_accuracy)
