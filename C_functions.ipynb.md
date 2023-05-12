# Develop Generalizable Machine Learning Tools
## Purpose
***To develop autonomous and semi-autonomous pipelines for testing the efficacy of CatBoost ML models at predicting biomarkers and health outcomes.***

***To develop preliminary ML tools for personalized, scalable medical predictions***

## Methods
### Data Setup Function
```
def predict_and_plot(model, X_validation, y_validation, y):
    
    ### Predictions ###
    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    
    ### Plotting ###
    # Plot the predictions
    fig, ax = plt.subplots()
    ax.scatter(y_validation, a_df)

    ax.plot([y.min(), y.max()], [y.min(), y.max()], 
            'k-', 
            linewidth=1, 
            markersize=120
    )
    
    #Plot axis titles
    ax.set_xlabel('Actual {}'.format(str(ylabel)))
    ax.set_ylabel('Predicted {}'.format(str(ylabel)))

    #Title of the plot
    plot_title = input("Plot Title:")
    show_iters = model.get_param('iterations')  
    ax.set_title(plot_title + "\nIterations: {}".format(str(show_iters))
                 ,fontsize=15
    )
   
    #cordinates for the R2 value box
    xmin, xmax, ymin, ymax = plt.axis()
    yrange = ymax-ymin
    xrange = xmax-xmin

            
    #Plotting the R2 score and MSE
    ax.annotate("R2: {}".format(str(r2_score(y_validation, a_df).round(2)))+'\nMSE: {}'.format(str(mean_squared_error(y_validation, a_df).round(2))),
                xy=((xmin+(0.1*(xrange))),(ymax-(0.15*(yrange)))), 
                fontsize=12,
                bbox={'facecolor': 'white', 'alpha': 1, 'pad': 10}
    )

    
    #Save the plot
    fig_name = input('Figure name')
    plt.savefig("%s.pdf" % fig_name, bbox_inches='tight')
    
    ### Feature Importance ###

    feat = model.get_feature_importance(data=pool,
                       prettified=True,

    )
    
    print(feat)

```

### Model Function
```


```

### Plotting Function
```


```

### Model, Predict, and Plot Function 
```


```

### Regression Pipeline
```


```

### Regression Cycler
```


```

### Optimized Regression 
```


```

### Optimized Regression Cycler
```


```

### Classification Pipeline
```


```

### Classifier Cycler
```


```

### Lymphocyte Predictor 2000
```


```

### Dose Predictor 2000
```


```

## Findings
- The pipelined CatBoost functions gave reproducible, accurate results for the regression predictions and somewhat accurate classification of health outcomes in the monkeys. 
- The regression models gave more accurate predictions than the classification models, though I suspect it is due to the limited data the classification models are trained on. 
- The optimized models gave variable predictions and often did not perform as well as the minimally tuned (iterations and learning rate) models. 
- lymphocyte_predictor_2000 and dose_predictor_2000 work well with the data and are awaiting trial with new data

In all, it was shown that these models are scalable to the point that they can make de novo predictions which is clinically relevant for progressing personalized medicine. 
