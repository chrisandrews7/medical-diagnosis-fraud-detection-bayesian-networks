from typing import List, Tuple, Optional, Callable
import logging
from time import time
import bnlearn as bn
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from src.evaluation import Evaluation
from src.model import EvaluatedModel, EvaluatedModels

CONTINUOUS_THRESHOLD = 10
RANDOM_SEED = 42


class DiscreteBayesianNetwork:
    """
    Discrete Bayesian Network for probabilistic inference and evaluation
    """

    __data: pd.DataFrame
    __structure_learning_method: str
    __structure_score_type: Optional[str]
    __parameter_learning_method: str
    __total_bins: int
    __bnlearn_loglevel: int = 0

    def __init__(
        self,
        data: pd.DataFrame,
        structure_learning_method: str,
        structure_score_type: str,
        parameter_learning_method: str,
        total_bins: int,
        debug: Optional[bool] = False,
    ):
        self.__data = data
        self.__structure_learning_method = structure_learning_method
        self.__structure_score_type = structure_score_type
        self.__parameter_learning_method = parameter_learning_method
        self.__total_bins = total_bins

        if debug:
            logging.getLogger().setLevel(logging.DEBUG)
            self.__bnlearn_loglevel = 3

    def query(
        self, total_splits: int, target_variable: str, evidence: dict[str, int]
    ) -> pd.DataFrame:
        """
        Performs inference and returns a normalised probability for a query and supporting evidence
        P(v|e)
        """
        # Train, evaluate and run against our best performing model
        models = self.evaluate(total_splits, target_variable)
        model = models.best_model()
        logging.info(
            "Found the best model with a Balanced Accuracy of %f",
            model.evaluation.balanced_accuracy,
        )

        # Ensure any evidence columns haven't already been dropped by the model
        filtered_evidence = {
            key: value
            for key, value in evidence.items()
            if key in model.model["model"].nodes()
        }

        # Discretise the evidence using the same bins found in the model
        processed_evidence = model.process_values_func(filtered_evidence)
        logging.info("Processed evidence to %s", processed_evidence)

        # Run inference
        inference_start = time()
        probability = bn.inference.fit(
            model.model,
            variables=[target_variable],
            evidence=processed_evidence,
            verbose=self.__bnlearn_loglevel,
            to_df=True,
        )
        inference_total_time = time() - inference_start
        logging.info("Inference completed in %.4fs", inference_total_time)

        return probability.df

    def evaluate(self, total_splits: int, target_variable: str) -> EvaluatedModels:
        """
        Trains the model and performs inference on the dataset whilst evaluating
        and returning the average performance across n splits
        """
        # Split the data into n splits
        split_data = self.__split_data(self.__data, total_splits=total_splits)

        models = EvaluatedModels()

        for i, (train_data, test_data) in enumerate(split_data):
            logging.info("Running with split %d", i + 1)

            # This processing must be done on each split rather than the entire dataset before training
            # As the preprocessing is
            process_values, processed_data = self.__preprocess_data(
                train_data, self.__total_bins
            )

            model, structure_learning_total_time, parameter_learning_total_time = (
                self.__train(processed_data, target_variable)
            )
            logging.info("Model trained")

            # Discretise the test data to the same bins already available
            processed_test_data = process_values(test_data)

            # Use only columns still in the model
            # as some may have been dropped in structure learning
            # Dont let the prediction see the target value, as it will treat it as a prior!!
            filtered_test_data = processed_test_data.filter(
                items=model["model"].nodes()
            ).drop(columns=[target_variable])

            # Run inference
            logging.info("Running inference")

            y_predicted_probabilities = []
            y_true = []

            inference_start = time()
            for index, row in filtered_test_data.iterrows():
                # Run fit not predict here
                # We want the full probability not the likelihood
                # As our most of our metrics rely on that not a binary value
                # Plus we want to properly understand our model and its uncertainty
                result = bn.inference.fit(
                    model,
                    variables=[target_variable],
                    evidence=row.to_dict(),
                    verbose=0,
                    to_df=True,
                )

                y_probability = result.df["p"][1]

                if np.isnan(y_probability):
                    # We could set this to 0.5 but it will skew our results
                    # As this isnt the prior known probability
                    # Better to skip
                    logging.warning("Error running inference for %s, skipping", row)
                    continue

                y_predicted_probabilities.append(y_probability)
                y_true.append(test_data.loc[index, target_variable])

            inference_total_time = time() - inference_start

            # Evaluate using common metrics for model accuracy etc
            evaluation = Evaluation(y_predicted_probabilities, y_true)
            evaluation.structure_learning_time = structure_learning_total_time
            evaluation.parameter_learning_time = parameter_learning_total_time
            evaluation.inference_time = inference_total_time

            models.append(EvaluatedModel(model, process_values, evaluation))

        return models

    def __split_data(
        self, input: pd.DataFrame, total_splits: int
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Cross validator that splits the data into x folds
        providing test and training data
        """

        # Split data up into splits
        kf = KFold(n_splits=total_splits, shuffle=True, random_state=RANDOM_SEED)
        logging.info("Creating %d splits", kf.get_n_splits())

        output: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
        for i, (split_train_index, split_test_index) in enumerate(kf.split(input)):
            logging.debug(
                "Fold %d - Training %s, Testing %s",
                i + 1,
                split_train_index,
                split_test_index,
            )
            output.append((input.iloc[split_train_index], input.iloc[split_test_index]))

        return output

    def __preprocess_data(
        self, input: pd.DataFrame, total_bins: int
    ) -> Tuple[Callable[[pd.DataFrame], pd.DataFrame], pd.DataFrame]:
        """
        Discretise any continuous variables into groups/bins
        """
        continuous_numeric_variables = [
            column
            for column in input.columns
            if len(input[column].unique()) >= CONTINUOUS_THRESHOLD
            and input[column].dtype in [int, float]
        ]
        logging.info(
            "Discretizing %s variables into %d bins",
            continuous_numeric_variables,
            total_bins,
        )

        # String is object in pandas land
        category_variables = [
            column for column in input.columns if input[column].dtype in [object]
        ]
        logging.info("Making labels from %s variables ", category_variables)

        # Create bins
        # Using KBinsDiscretizer over bnlearn.discretize due to speed
        # bnlearn is too slow to be used on any larger dataset
        discretiser = KBinsDiscretizer(
            n_bins=total_bins,
            encode="ordinal",  # Easiest to debug with
            strategy="quantile",
            random_state=RANDOM_SEED,
        )

        # Turn any categories from strings/objects to bins
        # bnlearn likes only numbers to play with ;)
        label_maker = OrdinalEncoder(
            # Required for transform_values() to set nil values to
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
        )

        # Fit and transform our data
        preprocessor = ColumnTransformer(
            transformers=[
                ("discretiser", discretiser, continuous_numeric_variables),
                ("label_maker", label_maker, category_variables),
            ],
            remainder="passthrough",
            verbose_feature_names_out=False,
        )
        # DataFrame came in so must go out as DataFrame
        preprocessor.set_output(transform="pandas")

        # Fit our data so transform_values knows about that fit
        # for transforms later
        transformed_data = preprocessor.fit_transform(input)

        logging.debug(
            "Created labels %s",
            preprocessor.named_transformers_["label_maker"].categories,
        )
        logging.debug(
            "Created bins %s",
            preprocessor.named_transformers_["discretiser"].bin_edges_,
        )

        # ColumnTransformer reorders our data so put it back in order
        transformed_data = transformed_data[input.columns]

        # Return a method to allow any additional values to find their bins
        # without leaking the transformer pipeline outside of this function
        def transform_values(data: pd.DataFrame | dict) -> pd.DataFrame | dict:
            """
            Transform any subsequent data into the same transformed structure that was fitted
            """
            if isinstance(data, dict):
                # KBinsDiscretiser and OrdinalEncoder requires all the same columns it was fitted with
                # so add any missing columns with a default value just for transform()
                complete_data = pd.DataFrame(
                    [
                        {
                            column: data.get(
                                column, "" if column in category_variables else 0
                            )
                            for column in input.columns
                        }
                    ]
                )

                output = preprocessor.transform(complete_data)

                # Return only the data that came in, remove the data we added above
                return {column: output[column].iloc[0] for column in data.keys()}

            output = preprocessor.transform(data)

            # ColumnTransformer reorders our data so put it back in order
            output = output[input.columns]

            return output

        return transform_values, transformed_data

    def __train(self, training_data: pd.DataFrame, target_variable: str):
        """
        Translates the data into nodes and learns the best causal structure
        and relationship between the nodes complete with the conditional
        probability table for each node
        """

        logging.info(
            "Learning the structure using %s and %s",
            self.__structure_learning_method,
            self.__structure_score_type,
        )

        learn_arguments = {
            "methodtype": self.__structure_learning_method,
            "verbose": self.__bnlearn_loglevel,
            # "params_pc": {"ci_test": "chi_square", "alpha": 0.5},
        }

        if self.__structure_score_type:
            learn_arguments["scoretype"] = self.__structure_score_type

        if self.__structure_learning_method in ["cl", "nb"]:
            learn_arguments["root_node"] = target_variable
        elif self.__structure_learning_method in ["tan"]:
            # Class node and root node cannot be the same in TAN
            learn_arguments["root_node"] = training_data.columns[0]
            learn_arguments["class_node"] = target_variable

        # Learn the structure
        structure_learning_start = time()
        model = bn.structure_learning.fit(training_data, **learn_arguments)
        structure_learning_total_time = time() - structure_learning_start

        model = bn.independence_test(
            model,
            training_data,
            alpha=0.05,
            verbose=self.__bnlearn_loglevel,
        )
        logging.debug(
            "Computed edge strength \n %s", model["independence_test"].to_markdown()
        )

        logging.info(
            "Learning parameters using %s",
            self.__parameter_learning_method,
        )

        # Create the CPTs
        parameter_start = time()
        model = bn.parameter_learning.fit(
            model,
            training_data,
            methodtype=self.__parameter_learning_method,
            verbose=self.__bnlearn_loglevel,
        )
        parameter_learning_total_time = time() - parameter_start

        return model, structure_learning_total_time, parameter_learning_total_time
