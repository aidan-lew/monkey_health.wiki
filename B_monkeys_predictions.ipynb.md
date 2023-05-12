# Testing ML Methodology 
## Purpose
***To hardcode CatBoost regression and classification models for biomarker and health outcome predictions***

## Methods
1.) Regression

2.) Classification

## Findings
The analysis here is erroneous in some spots (like fitting models to X and y, not the X_train and y_train). The correct model formations are in [C_functions.ipynb](https://github.com/aidan-lew/monkey_health/blob/main/C_functions.ipynb) and  [D_model_comparisons.ipynb](https://github.com/aidan-lew/monkey_health/blob/main/D_model_comparisons.ipynb). Moreover, this code is for proof of concept and to show methodology to be refined in the subsequent expositions. 

1.) Biomarker predictions (Regression)
    `CatBoostRegression` was found to be a successful method of predicting continuous variables in the dataset (like biomarkers and radiation dose) and was able to seamlessly train on the categorical features in the data. 

2.) Health outcome predictions (Classification)
    `CatBoostClassifier` was found to be a somewhat successful method of predicting health outcomes in the monkeys, though I suspect that the limitations are due to the data the models were trained on. I would recommend combining the biomarker data and health outcome data to give the model more to train on and for more powerful predictions. 