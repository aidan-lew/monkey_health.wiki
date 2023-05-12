# Develop Generalizable Machine Learning Tools
## Purpose
***To develop autonomous and semi-autonomous pipelines for testing the efficacy of CatBoost ML models at predicting biomarkers and health outcomes.***

***To develop preliminary ML tools for personalized, scalable medical predictions***

## Methods
### Plotting Function

### Model Function

### Model, Predict, and Plot Function 

### Data Setup Function

### Regression Pipeline

### Classification Pipeline

### Optimized Regression 

### Classifier Cycler

### Regression Cycler

### Optimized Regression Cycler

### Lymphocyte Predictor 2000

### Dose Predictor 2000


## Findings
- The pipelined CatBoost functions gave reproducible, accurate results for the regression predictions and somewhat accurate classification of health outcomes in the monkeys. 
- The regression models gave more accurate predictions than the classification models, though I suspect it is due to the limited data the classification models are trained on. 
- The optimized models gave variable predictions and often did not perform as well as the minimally tuned (iterations and learning rate) models. 
- lymphocyte_predictor_2000 and dose_predictor_2000 work well with the data and are awaiting trial with new data

In all, it was shown that these models are scalable to the point that they can make de novo predictions which is clinically relevant for progressing personalized medicine. 
