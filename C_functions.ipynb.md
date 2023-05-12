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

In its current form, the function will ask the user to declare what feature the model will predict, how many categorical features are in the dataset, and how large of a test sample the user wants (0.3 is 30% test size). While the `input()` functions can be altered to reduce the amount of user interaction, the user interface allows for rapid testing and customizability. An example inquiry and response for the inout is below:
```
Target Feature Column: LYMPHOCYTES_(%)
How many categorical columns: 2
Test Size 0.3
``` 
This information tells the the algorithm how to split the data both into target vs. non-target groups, and into train vs. test data, which allows for the model to be formed and predictions made. 

2. Modeling and predicting
```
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
```
This model and predict code creates a `CatBoostRegressor` model that is trained using parameters that the user specifies. The code then trains the model on the "train" data that was specified in the data setup phase and predicts the "test" or "validation" data. 

The current code can be modified to include input of every parameter that the user wished, but currently asks for iterations, learning rate, and early stopping rounds (how soon should the model stop training if it begins to overfit). An example of the input is below:

```
Iterations: 1000
Learning Rate: 0.5
Stopping Rounds: 5
```
3. Plotting and evaluating 
The algorithm has now made a model and calculated prediction. Thus, we are ready to visualize and assess the predictions the model makes with the following code (note, the code will also ask for a title for the plot and a filename if you choose to save the figure).

```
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

The output will include the R2 and MSE of the predictions as well as the scatterplot of the predicted datapoints vs. the acctual values in the dataset. The model will also output the feature importances using `CatBoost` built-in `get_feature_importance()` method. An example output is as follows:

```
Plot Title: Predicting Mulit Monkey Lymphocyte Using 5 Features
Figure name cat-multi-5
              Feature Id  Importances
0               NEUT_(%)    91.589077
1               MONO_(%)    3.099477
2                EOS_(%)    2.287977
3         ABS_MONO_(/uL)    2.228533
4  Hemaglobin_(HGB_g/dL)    0.794935
```
![catboost_cat-multi-5](https://github.com/aidan-lew/monkey_health/assets/67328773/bd2e4a1f-cab6-4966-8aa2-3d4218b502bf)


In its entirety, the function is as follows:
```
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
To automate the prediction of in the different features in the dataframe, the `cycle_feature_regression_predictions` function loops the `regression_pipeline` through the features in the dataframe making new train/test splits, model formations, feature importance calculations, etc. with each feature. The biggest difference between the cycler and thee pipeline is the beginning code:

```
    cat_list = ['ID', 'Species', 'IRRAD', 'SEX', 'TYPE', 'DAYS_SINCE_IRRAD', 'MONTHS_SINCE_IRRAD', 'MONTHS AT IRRAD']
    cat_cols = int(input('How many categorical columns:'))
```
The `cat_list` allows the user to specify which features the loop should ignore when making predictions. 

The full regression cycler is below:

```
def cycle_feature_regression_predictions (df):
    
    cat_list = ['ID', 'Species', 'IRRAD', 'SEX', 'TYPE', 'DAYS_SINCE_IRRAD', 'MONTHS_SINCE_IRRAD', 'MONTHS AT IRRAD']
    cat_cols = int(input('How many categorical columns:'))
    
    for (columnName, columnData) in df.iteritems():
        if columnName in  cat_list:
            continue
        else:     
            ### Data Setup ###

            (train_df, test_df)= df, df 

            #data labeling
            ylabel = columnName
            y = df[ylabel]
            X = df.drop(['ID',ylabel],axis=1)

            #declare catagorical features
            cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))

            #put data into pool
            pool = Pool(data=X, label=y, cat_features=cat_features)

            #train tesr split
            #test_size = float(input('Test Size'))
            test_size = 0.3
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
            iterations = 1000
            learning_rate = 0.5
            early_stopping_rounds = 2


            model = CatBoostRegressor(iterations=iterations, 
                                      learning_rate=learning_rate,
                                       early_stopping_rounds= early_stopping_rounds
                                     )
            model.fit(X_train,y_train,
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
            #plot_title = input("Plot Title:")
            #show_iters = model.get_param('iterations')  
            ax.set_title("%s" % ylabel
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
    

            plt.show() 
            
            #Save the plot
            fig_name = input ('fig name')
            plt.savefig("catboost_cycle_%s.pdf" % fig_name, bbox_inches='tight')

        
            ### Feature Importance ###

            feat = model.get_feature_importance(data=pool,
                               prettified=True,

            )

            print(feat)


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
