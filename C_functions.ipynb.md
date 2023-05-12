# Develop Generalizable Machine Learning Tools
## Purpose
***To develop autonomous and semi-autonomous pipelines for testing the efficacy of CatBoost ML models at predicting biomarkers and health outcomes.***

***To develop preliminary ML tools for personalized, scalable medical predictions***

## Methods
The purpose of these functions is to 

### Regression Pipeline
For the regression pipeline, the workflow follows the following steps
1. Data setup
```
 ### Data Setup ###
    
    (train_df, test_df)= df, df 
    
    #data labeling
    ylabel = input('Target Feature Column:')  
    y = df[ylabel]
    X = df.drop(['ID',ylabel],axis=1)
    
    #declare catagorical features
    cat_cols = int(input('How many catagorical columns:'))
    cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))
    
    #put data into pool
    pool = Pool(data=X, label=y, cat_features=cat_features)
    
    #train tesr split - 30% test
    test_size = float(input('Test Size'))
    data= train_test_split(X, y, test_size=test_size, random_state=0)

    #The order of this matters#
    X_train, X_validation, y_train, y_validation= data

    train_pool = Pool(
        data = X_train,
        label = y_train,
        cat_features = cat_features
    )
    

    validation_pool = Pool(
        data = X_validation,
        label = y_validation,
        cat_features = cat_features
    )

```
The data needs to be loaded with all categorical features to the far left side of the dataframe so that they can be easily declared to CatBoost. 

In its current form, the function will ask the user to declare what feature the model will predict, how many categorical features are in the dataset, and how large of a test sample the user wants. While the `input()` functions can be altered to reduce the amount of user interaction, the user interface allows for rapid testing and customizability. An example inquiry and response for the inout is below:
```
Target Feature Column: LYMPHOCYTES_(%)
How many categorical columns: 2
Test Size 0.3
``` 

2. Modeling and predicting
3. Plotting and evaluating 


In its entirety, the function is as follows:
```
### pipeline for regression - data to plotting

def regression_pipeline (df):
    ### Data Setup ###
    
    (train_df, test_df)= df, df 
    
    #data labeling
    ylabel = input('Target Feature Column:')  
    y = df[ylabel]
    X = df.drop(['ID',ylabel],axis=1)
    
    #declare catagorical features
    cat_cols = int(input('How many catagorical columns:'))
    cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))
    
    #put data into pool
    pool = Pool(data=X, label=y, cat_features=cat_features)
    
    #train tesr split - 30% test
    test_size = float(input('Test Size'))
    data= train_test_split(X, y, test_size=test_size, random_state=0)

    #The order of this matters#
    X_train, X_validation, y_train, y_validation= data

    train_pool = Pool(
        data = X_train,
        label = y_train,
        cat_features = cat_features
    )
    

    validation_pool = Pool(
        data = X_validation,
        label = y_validation,
        cat_features = cat_features
    )
    
    ### Model Formation ###
    iterations = float(input('Iterations:'))
    learning_rate = float(input('Learning Rate:'))
    early_stopping_rounds = float(input('Stopping Rounds:'))
    
    model = CatBoostRegressor(iterations=iterations, 
                              learning_rate=learning_rate,
                               early_stopping_rounds= early_stopping_rounds
                             )
    model.fit(X_train, y_train,
              cat_features=cat_features,
              verbose=False
         )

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
    #show_iters = model.get_param('iterations')  
    ax.set_title(plot_title #+ "\nIterations: {}".format(str(show_iters))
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
    plt.savefig("catboost_%s.pdf" % fig_name, dpi=900, bbox_inches='tight')

    ### Feature Importance ###

    feat = model.get_feature_importance(data=pool,
                       prettified=True,

    )
    
    print(feat)
    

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
