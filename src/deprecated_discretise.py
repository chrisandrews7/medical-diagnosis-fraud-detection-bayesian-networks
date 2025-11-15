from typing import Tuple
import logging
import bnlearn as bn
import pandas as pd

"""
Deprecated discretisation functions

- bnlearns discretize is too compuationally heavy to use with any medium/larger datasets
- qcut works ok but KbinsDiscretiser already provides the methods to search which bins evidence belongs to
"""


def auto_discretise(
    input: pd.DataFrame, target_variable: str
) -> Tuple[pd.DataFrame, dict[str, list[pd.Interval]]]:
    """
    Returns discretised data for any continuous variables in the dataset
    using the principled Bayesian discretization method
    """
    # Find any continuous random variables
    continuous_variables = [
        column for column in input.columns if len(input[column].unique()) >= 10
    ]
    logging.info("Discretizing %s variables", continuous_variables)

    # Create a list of edges by connecting target to every other variable
    edges = [
        (target_variable, column)
        for column in input.columns
        if column != target_variable
    ]
    discretised_data = bn.discretize(
        input,
        edges,
        continuous_variables,
        max_iterations=1,
    )

    bins: dict[str, list[pd.Interval]] = {}

    for continuous_variable in continuous_variables:
        bins[continuous_variable] = discretised_data[continuous_variable].cat.categories

    return discretised_data, bins


def fixed_discretise(
    input: pd.DataFrame, total_bins: int
) -> Tuple[pd.DataFrame, dict[str, list[pd.Interval]]]:
    """
    Returns discretised data for any continuous variables in the dataset
    putting an equal amount of data into n bins
    """
    # Find any continuous random variables
    continuous_variables = [
        column
        for column in input.columns
        if len(input[column].unique()) >= 10 and input[column].dtype in ["float", "int"]
    ]
    logging.info("Discretizing %s variables", continuous_variables)

    discretised_data = input.copy()

    all_bins: dict[str, list[pd.Interval]] = {}

    # Break any continuous data into equal sized bins
    for continuous_variable in continuous_variables:
        discretised_data[continuous_variable], bins = pd.qcut(
            discretised_data[continuous_variable],
            q=total_bins,
            duplicates="drop",
            retbins=True,
        )
        # Translate to intervals like bnlearn for consistency
        all_bins[continuous_variable] = [
            pd.Interval(left=bins[i], right=bins[i + 1], closed="right")
            for i in range(len(bins) - 1)
        ]

    return discretised_data, all_bins


def discretise_values(
    bins: dict[str, list[pd.Interval]], values: dict[str, int]
) -> dict[str, pd.Interval]:
    """
    Transforms a continuous variable into its corresponding bin
    """
    discretised_values = values.copy()

    for key, value in values.items():
        if key not in bins:
            continue

        corresponding_bins = bins[key]

        # Find which bin this value belongs to
        for interval in corresponding_bins:
            if value in interval:
                discretised_values[key] = interval
                break

    return discretised_values
