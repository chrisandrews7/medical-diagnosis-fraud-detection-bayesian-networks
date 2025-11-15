# Fraud Detection and Medical Diagnosis using Probabilistic AI

This study applies probabilistic AI to predict heart disease and fraud using discrete Bayesian networks. It evaluates a range of methods to learn the most optimal network structure and different discretisation methods and their effectiveness. Models are evaluated using balanced accuracy, KL divergence, F1, AUC. The findings demonstrate that larger datasets with features with fewer dependencies result in many algorithms converging in predictive performance. While complex interdependent features benefit from scoring based algorithms, in particular Hill Climbing with K2 results in high predictive accuracy and calibration. It  shows quantile binning if carefully calibrated can significantly improve model performance.

## Datasets 

- Heart Disease - https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset 
- Synthetic Fraud - https://www.kaggle.com/datasets/samayashar/fraud-detection-transactions-dataset

## Installation

- Install [uv](https://github.com/astral-sh/uv) package manager.

- Install required dependencies
```bash
uv sync
```

Alternatively [requirements.txt](./requirements.txt) has also been generated if uv cannot be used.

## Analysis

Analysis on the models metrics, structures and original data are available in notebook format:

- [fraud_analysis.ipynb](./fraud_analysis.ipynb)
- [heart_analysis.ipynb](./heart_analysis.ipynb)

<table>
<tr>
<td align="center"><b>Heart Disease</b></td>
<td align="center"><b>Fraud</b></td>
</tr>
<tr>
<td><img src="./images/heart_structure.png" alt="Heart disease Bayesian network structure"></td>
<td><img src="./images/fraud_structure.png" alt="Fraud Bayesian network structure"></td>
</tr>
</table>

## Running

### Evaluate

Evaluate creates and evaluates the differing models configurations with a selection of different structural learning algorithms, bin sizes and folds.  
The evaluation is the average of all the folds.  
The output of each evaluation is stored in the [results](./results/) folder.  
This includes a csv with all the model evaluation metrics, and the DAG in png format for each model.  
Which is then aggregated and visualised in the notebooks in [Analysis](#analysis).  

```bash
uv run fraud_evaluate.py
uv run heart_evaluate.py
```

### Query
Run specific probabalistic queries against the best model for both datasets:

```bash
uv run fraud_query.py
uv run heart_query.py
```
