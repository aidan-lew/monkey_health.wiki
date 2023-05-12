# Testing ML Methodology 
## Purpose
***To hardcode CatBoost regression and classification models for biomarker and health outcome predictions***

## Methods
CatBoost is a gradient boosting ML framework that can endogenously process non-numeric features which is unique among gradient boosting models. In general, gradient boosting makes decision trees based on the data features to try and predict the end value "leafs". These decision trees are quite bad at making predictions. However, gradient boosting makes sequential decision trees that learn from the mistakes of the previous trees to make iteratively more accurate predictions. 

Two prevalent uses of gradient boosting ML are regression problems (where the output is a continuous variable) and classification problems (where the output is a discrete variable).

1.) Regression
If one wants to predict the levels of biomarkers (or dose, age, etc.) regression ML is a great tool for predicting such continuous variables. In the featured analysis, I found that the `CatBoostRegressor` model is easy to use both to train and to obtain accurate predictions with minimal parameter tuning. I also tested the efficacy of making predictions on new data with a pre-trained model (using the multi monkey data trained model to make single monkey predictions) which worked, and visa versa (using the single monkey model to predict multi monkey data) which did not make accurate predictions mostly due to the limited data in the training set.


2.) Classification
To predict the health outcomes of the monkeys, one can use classification ML to predict if a monkey did vs. did not experience a health malady. The `CatBoostClassifier` model works similarly to the `CatBoostRegressor` making much of the data setup translatable which is good for development scaling. There are also easily implementable evaluation metric packages like the `scikit-learn classification_report()`.


## Findings
The analysis here is erroneous in some spots (like fitting models to X and y, not the X_train and y_train). The correct model formations are in [C_functions.ipynb](https://github.com/aidan-lew/monkey_health/blob/main/C_functions.ipynb) and  [D_model_comparisons.ipynb](https://github.com/aidan-lew/monkey_health/blob/main/D_model_comparisons.ipynb). Moreover, this code is for proof of concept and to show methodology to be refined in the subsequent expositions. 

1.) Biomarker predictions (Regression)
    `CatBoostRegression` was found to be a successful method of predicting continuous variables in the dataset (like biomarkers and radiation dose) and was able to seamlessly train on the categorical features in the data. 

2.) Health outcome predictions (Classification)
    `CatBoostClassifier` was found to be a somewhat successful method of predicting health outcomes in the monkeys, though I suspect that the limitations are due to the data the models were trained on. I would recommend combining the biomarker data and health outcome data to give the model more to train on and for more powerful predictions. 