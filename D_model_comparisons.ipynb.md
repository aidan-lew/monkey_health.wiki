# Compare & Pipeline Other ML Models
## Purpose
***To test the efficacy of ElasticNet and XGBoost model predictions and compare them to each other and to the CatBoost models***

## Methods 
1. ElasticNet
   - 1.a. Pipeline formation
   - 1.b. Predictions with and without features where NaN values had to be converted
   - 1.c. ElasticNet predictions

2. XGBoost
   - 1.a. Pipeline formation
   - 1.b. XGBoost regression (biomarker predictions)
   - 1.c. XGBoost classification (health outcome predictions)

## Findings
The `ElasticNet` and `XGBoost` models performed comparable to each other and with the `CatBoost` models even with minimal tuning. However, from a development standpoint, `ElasticNet` is extremely limited by not being able to train on categorical features and `None` type datapoints. It was also not apparent how to use `ElasticNet` for classification problems and thus, `ElasticNet` should be used within the context of simple, numeric regressions. 

`XGBoost` was able to train on more data than `ElasticNet` and also has a built-in classification function, but still remained less scalable than the `CatBoost` models as `XGBoost` needs to have categorical features be transformed into "dummy variables" in order to train on them. This transformation is not a huge issue, but a considerable one when trying to scale the models for general use.