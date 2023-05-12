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
The `cat_list` allows the user to specify which features the loop should ignore when making predictions. Also of note, the code will only ask for how many categorical features are in the model (should all be on the lefthand side of the dataframe) and parameters can be specified directly in the code for all models to be tuned to.

The full regression cycler is below:

```
### Regression cycler function 
## could be split into seperate functions andd then combine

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
        
            ### Feature Importance ###

            feat = model.get_feature_importance(data=pool,
                               prettified=True,
            )
            
            print(feat)



```
### Optimized Regression 
The optimized regression pipeline follows the standard `regression_pipeline` workflow but utilized the `optuna` parameter tuning library to automatically find optimal parameters for a certain model prediction set. The `optomized_regression_pipeline` requires an additional `objective` function to tell `optuna` which parameters to test in its search.

```
def objective(trial):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    param = {
        "loss_function": trial.suggest_categorical("loss_function", ["RMSE", "MAE"]),
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-5, 1e0),
        #"iterations" : trial.suggest_int("iterations", 1, 100000),
        "l2_leaf_reg": trial.suggest_loguniform("l2_leaf_reg", 1e-2, 1e0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 0.1),
        "depth": trial.suggest_int("depth", 1, 10),
        "boosting_type": trial.suggest_categorical("boosting_type", ["Ordered", "Plain"]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 2, 20),
        "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 20),  
    }
    if param["bootstrap_type"] == "Bayesian":
        param["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 10)
    elif param["bootstrap_type"] == "Bernoulli":
        param["subsample"] = trial.suggest_float("subsample", 0.1, 1)

    model = cb.CatBoostRegressor(**param, iterations=1000, early_stopping_rounds=5)

    model.fit(X_train, y_train, cat_features=cat_features, eval_set=[(X_validation, y_validation)], verbose=0, early_stopping_rounds=100)

    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    accuracy = r2_score(y_validation, a)
    return accuracy
```
The `optomized_regression_pipeline` also takes advantage of separate `data_setup` and `predict_and_plot` functions for code brevity, which is taken directly from the `regression_pipeline` code:
```
def data_setup (df):    
    ### Data Setup ###
    
    (train_df, test_df)= df, df 
    
    #data labeling
    global X, y, ylabel
    ylabel = input('Target Feature Column:')  
    y = df[ylabel]
    X = df.drop(['ID',ylabel],axis=1)
    
    #declare catagorical features
    global cat_features
    cat_cols = int(input('How many catagorical columns:'))
    cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))
    
    #put data into pool
    global pool
    pool = Pool(data=X, label=y, cat_features=cat_features)
    
    #train tesr split - 30% test
    test_size = float(input('Test Size'))
    data= train_test_split(X, y, test_size=test_size, random_state=0)

    #The order of this matters#
    global  X_train, X_validation, y_train, y_validation
    X_train, X_validation, y_train, y_validation= data
    
    global train_pool
    train_pool = Pool(
        data = X_train,
        label = y_train,
        cat_features = cat_features
    )
    
    global validation_pool
    validation_pool = Pool(
        data = X_validation,
        label = y_validation,
        cat_features = cat_features
    )

```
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

In its entirety, the `optomized_regression_pipeline` is below. It is normal for the code to run as long as you specify in `timeout` parameter (600 is 600 seconds a.k.a 10 minutes). This pipeline will ask if the user wants the model to be optimized (1=yes, 0=no) and if the user doesn't want to wait for the optimization they can specify parameters like in the `regression_pipeline`

```
def optomized_regression_pipeline (df):
    
    data_setup(df)
    
    opq = int(input('Do you want this optomized? (1/0)'))
    
    if opq == 1:
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=50, timeout=600)
        trial = study.best_trial
        
        model = CatBoostRegressor(**trial.params)
        model.fit(X_train, y_train, cat_features=cat_features, verbose=False)
        
        predict_and_plot(model, X_validation, y_validation, y)
        
    else: 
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

        predict_and_plot(model, X_validation, y_validation, y)

```

### Optimized Regression Cycler
While it looks like a lot, the `optomized_regression_cycler` combines the concepts from the `optomized_regression_pipeline` and `cycle_feature_regression_predictions` to cycle through the feature predictions with optimized models. ⚠️  WARNING!!! ⚠️ the optimization cycling can lead to non-reproducable results and worse performing models. 

That being said, it's cool and you PI usually wants to see it so here's the parts for the `optomized_regression_cycler`
1. The data setup
```
def cycler_data_setup (df):

    ### Data Setup ###

    (train_df, test_df)= df, df 

    #data labeling
    
    global ylabel, y, X
    ylabel = columnName
    y = df[ylabel]
    X = df.drop(['ID',ylabel],axis=1)

    #declare catagorical features
    global cat_features
    cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))

    #put data into pool
    global pool
    pool = Pool(data=X, label=y, cat_features=cat_features)

    #train tesr split
    #test_size = float(input('Test Size'))
    test_size = 0.3
    data= train_test_split(X, y, test_size=test_size, random_state=0)

    #The order of this matters#
    global  X_train, X_validation, y_train, y_validation
    X_train, X_validation, y_train, y_validation= data

    global train_pool
    train_pool = Pool(
        data = X_train,
        label = y_train,
        cat_features = cat_features
    )

    global validation_pool
    validation_pool = Pool(
        data = X_validation,
        label = y_validation,
        cat_features = cat_features
    )

```
2. The plotter

```
def cycler_plotter (model, X_validation, y_validation, y):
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
    show_iters = model.get_param('iterations')  
    ax.set_title(ylabel + "\nIterations: {}".format(str(show_iters))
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

    ### Feature Importance ###

    feat = model.get_feature_importance(data=pool,
                       prettified=True,

    )

    print(feat)
    

```
3. Optuna objective
```
def cycler_objective(trial):
    param = {
        "loss_function": trial.suggest_categorical("loss_function", ["RMSE", "MAE"]),
        "learning_rate": trial.suggest_loguniform("learning_rate", 1e-5, 1e0),
        #"iterations" : trial.suggest_int("iterations", 1, 100000), - makes too long/comp really doesn't like it
        "l2_leaf_reg": trial.suggest_loguniform("l2_leaf_reg", 1e-2, 1e0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 0.1),
        "depth": trial.suggest_int("depth", 1, 10),
        "boosting_type": trial.suggest_categorical("boosting_type", ["Ordered", "Plain"]),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 2, 20),
        "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 20),  
    }
    if param["bootstrap_type"] == "Bayesian":
        param["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0, 10)
    elif param["bootstrap_type"] == "Bernoulli":
        param["subsample"] = trial.suggest_float("subsample", 0.1, 1)

    model = cb.CatBoostRegressor(**param)

    model.fit(X_train, y_train, cat_features=cat_features, eval_set=[(X_validation, y_validation)], verbose=0, early_stopping_rounds=100)

    global a, a_df
    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    accuracy = r2_score(y_validation, a)
    return accuracy
```
4. Put it all together
```
def optomized_regression_cycler (df):

    global cat_cols
    cat_cols = int(input('How many catagorical columns:'))
    cat_list = ['ID', 'Species', 'IRRAD', 'SEX', 'TYPE', 'DAYS_SINCE_IRRAD', 'MONTHS_SINCE_IRRAD', 'MONTHS AT IRRAD']   
    
    global columnName, columnData
    for (columnName, columnData) in df.iteritems():
        if columnName in  cat_list:
            continue
        else:     
            cycler_data_setup (df)
            
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction="maximize")
            study.optimize(cycler_objective, n_trials=50, timeout=600)
            trial = study.best_trial
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            
            model = CatBoostRegressor(**trial.params, iterations=1000,early_stopping_rounds=5)
            model.fit(X_train, y_train, cat_features=cat_features, verbose=False)
            
            cycler_plotter (model, X_validation, y_validation, y)

```

### Classification Pipeline
Quite literally, the `classifier_pipeline` is the exact same as the `regression_pipeline` except that it uses the `CatBoostClassifier` model instead of `CatBoostRegressor`.

The other difference is that the `classifier_pipeline` will output a confusion matrix and evaluation metrics that are appropriate for classification (accuracy, precision, recall, etc.)

```
def classifier_pipeline (df):
    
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
    
    model = CatBoostClassifier(iterations=iterations, 
                              learning_rate=learning_rate,
                               loss_function='Logloss',
                               custom_loss=['AUC','Accuracy'],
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
    # make confusion matrix
    cm = confusion_matrix(y_validation, a_df)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  #display_labels=clf.classes_
                                 )
    disp.plot()
    plt.grid(False)


    Accuracy = metrics.accuracy_score(y_validation, a_df)
    Precision = metrics.precision_score(y_validation, a_df)

    
    #Save the plot
    fig_name = input('Figure name')
    plt.savefig("%s.pdf" % fig_name, dpi=900, bbox_inches='tight')

    
    print('Accuracy:',Accuracy, 'Precision:',Precision)
    print(classification_report(y_validation, a_df))

```
An example input/output is:

```
Target Feature Column: Tumor_(Y/N)
How many catagorical columns: 0
Test Size 0.3
Iterations: 1000
Learning Rate: 0.5
Stopping Rounds: 5
Figure name Classification of Tumorigenesis Using 5 Features
Accuracy: 0.782608695652174 Precision: 0.3333333333333333
              precision    recall  f1-score   support

           0       0.81      0.95      0.88        37
           1       0.33      0.11      0.17         9

    accuracy                           0.78        46
   macro avg       0.57      0.53      0.52        46
weighted avg       0.72      0.78      0.74        46
```
<img width="473" alt="Screenshot 2023-05-12 at 11 39 57 AM" src="https://github.com/aidan-lew/monkey_health/assets/67328773/a72e0790-5853-4062-acae-ff1814881b7b">


### Classifier Cycler
As you can imagine, the `classification_cycler` is the same as the `cycle_feature_regression_predictions` function but with the tweaks made for classification vs regression. So here you go!

```
def classification_cycler (df):
    avoid_list = ['ID', 'Time_Under_Observation_(yrs)', 'Dose_(Gy)', 'Irrad_Age_(months)',
       'Years_Since_Irrad', 'Current_Age_(years)']
    
    cat_cols = int(input('How many catagorical columns:'))
    
    for (columnName, columnData) in df.iteritems():
        if columnName in avoid_list:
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

            #train tesr split - 30% test
            data= train_test_split(X, y, test_size=0.3, random_state=0)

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

            model = CatBoostClassifier(iterations=1000, 
                                      learning_rate=0.5,
                                       loss_function='Logloss',
                                       custom_loss=['AUC','Accuracy'],
                                       early_stopping_rounds=5
            )

            model.fit(X_train, y_train, 
                      cat_features=cat_features, 
                      verbose=False  
            )

            ### Predictions ###
            a = model.predict(X_validation)
            a_df = pd.DataFrame(a)

            ### Plotting ###
            
            # make confusion matrix
            cm = confusion_matrix(y_validation, a_df)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                          #display_labels=clf.classes_
                                         )
            disp.plot()
            plt.grid(False)


            Accuracy = metrics.accuracy_score(y_validation, a_df)
            Precision = metrics.precision_score(y_validation, a_df)
            print('Accuracy:',Accuracy, 'Precision:',Precision)
            print(classification_report(y_validation, a_df))
            print(ylabel)

```

### Lymphocyte Predictor 2000
In the previous functions, all predictions have been on data that post hoc, which is great for proof of concept and analysis, but for clinical relevance, ad hoc and de novo predictions need to be made. Therefore, the 'lymph_predictor_2000' allows for a user to input new measurements to get out a new lymphocyte prediction.

The methodology is to train a model based on the entirety of the known data. Then, based on the newly inputed data, the model makes a prediction as to what the lymphocyte count for that "patient" is.

The section below allows the user to specify which features they want (or have) de novo data for, which will also be the features within the dataset the model will be trained on. Note, it is important to have the feature you want to predict to have an initial input of 0 ex; `'LYMPHOCYTES_(%)':[0]`. It is important to use feature names that are the same as those in the training dataset.
```
    data = {
        'SEX': [input('Sex (M/F)')],
        'DOSE_(Gy)': [input('Radiation dose (Gy)')],
        'DAYS_SINCE_IRRAD': [input('Days since exposure')],
        'MONTHS AT IRRAD': [input('Age at exposure (mo)')],
        'AGE': [input('Age (yr)')],
        'NEUT_(%)':[input('Neutrophils (%)')],
        'MONO_(%)':[input('Monocytes (%)')],
        'EOS_(%)': [input('Eosinophils (%)')],
        'LYMPHOCYTES_(%)':[0]
    }
```
Before using the `lymph_predictor_2000` the user will also want to specify the `ylabel` as the feature to predict, the `cat_cols` as the number of categorical features in the data, and the parameters for the model. 

In all, here is the `lymph_predictor_2000` 🚀 
```
def lymph_predictor_2000 (df):
    
    data = {
        'SEX': [input('Sex (M/F)')],
        'DOSE_(Gy)': [input('Radiation dose (Gy)')],
        'DAYS_SINCE_IRRAD': [input('Days since exposure')],
        'MONTHS AT IRRAD': [input('Age at exposure (mo)')],
        'AGE': [input('Age (yr)')],
        'NEUT_(%)':[input('Neutrophils (%)')],
        'MONO_(%)':[input('Monocytes (%)')],
        'EOS_(%)': [input('Eosinophils (%)')],
        'LYMPHOCYTES_(%)':[0]
    }

    input_df = pd.DataFrame(data
                     )
    #make the training data
    ref_columns = input_df.columns
    df = df[ref_columns]

    ### Data Setup ###
    #data labeling
    ylabel = 'LYMPHOCYTES_(%)' 

    input_y = input_df[ylabel]
   
    y = df[ylabel]

    X = df
    X = X.drop([ylabel],axis=1)

    
    
    X = X.append(input_df)
    #declare categorical features
    cat_cols = 1
    cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))

    
    ### Model Formation ###
    iterations = 1000
    learning_rate = 0.5
    early_stopping_rounds = 2


    model = CatBoostRegressor(iterations=iterations, 
                              learning_rate=learning_rate,
                               early_stopping_rounds= early_stopping_rounds
                             )
    model.fit(X.iloc[:-1],y,
              cat_features=cat_features,
              verbose=False
         )

    
    
    ### Predictions ###
    
    a = model.predict([X.iloc[-1]])

    print('\nPredicted Lymphocyte Counts: {}'.format(a.round(2)))

```
An example input/output:

```
Sex (M/F) M
Radiation dose (Gy) 
Days since exposure 
Age at exposure (mo) 
Age (yr) 5.5
Neutrophils (%) 42.7
Monocytes (%) 7.1
Eosinophils (%) 0.3

Predicted Lymphocyte Counts: [49.86]
```

### Dose Predictor 2000
The `dose_predictor_2000` utilizes the same principles as the `lymph_predictor_2000` but includes more blood biomarker inputs and makes the target feature "DOSE_(Gy)". 

Here's the code:
```
def dose_predictor_2000 (df):
        
        data = {
        'SEX': [input('Sex (M/F)')],
        'DAYS_SINCE_IRRAD': [input('Days since exposure')],
        'MONTHS AT IRRAD': [input('Age at exposure (mo)')],
        'AGE': [input('Age (yr)')],
        'WBC_(K/uL)':[input('WBC (K/uL)')],
        'RBC_(M/uL)':[input('RBC (K/uL)')],
        'NEUT_(%)':[input('Neutrophils (%)')],
        'LYMPHOCYTES_(%)':[input('Lymphocytes (%)')],
        'MONO_(%)':[input('Monocytes (%)')],
        'EOS_(%)': [input('Eosinophils (%)')],
        'PLATLET_COUNT_(K/uL)':[input('Platelets (K/uL)')],
        'DOSE_(Gy)': [0],
    }

    input_df = pd.DataFrame(data
                     )

    #make the training data
    ref_columns = input_df.columns
    df = df[ref_columns]



    ### Data Setup ###
    #data labeling
    ylabel = 'DOSE_(Gy)' 

    global  input_y, y, X
    input_y = input_df[ylabel]
   

    y = df[ylabel]
    y = y.fillna(0)

    X = df
    X = X.drop([ylabel],axis=1)
    #X = X['DOSE_(Gy)'].fillna(0)

    
    
    X = X.append(input_df)
    #declare catagorical features
    cat_cols = 1
    cat_features= list(range(0,X[X.columns[:cat_cols]].shape[1]))

    
    ### Model Formation ###
    iterations = 1000
    learning_rate = 0.5
    early_stopping_rounds = 2


    model = CatBoostRegressor(iterations=iterations, 
                              learning_rate=learning_rate,
                               early_stopping_rounds= early_stopping_rounds
                             )
    model.fit(X.iloc[:-1],y,
              cat_features=cat_features,
              verbose=False
         )

    
    
    ### Predictions ###
    
    a = model.predict([X.iloc[-1]])

    print('\nPredicted Dose (Gy): {}'.format(a.round(2)))

```

And an example of input/output:

```
Sex (M/F) M
Days since exposure 2013
Age at exposure (mo) 59
Age (yr) 10.5
WBC (K/uL) 7.6
RBC (K/uL) 4.7
Neutrophils (%) 63.9
Lymphocytes (%) 29.4
Monocytes (%) 6.2
Eosinophils (%) 0.4
Platelets (K/uL) 335

Predicted Dose (Gy): [6.49]
```

## Findings
- The pipelined CatBoost functions gave reproducible, accurate results for the regression predictions and somewhat accurate classification of health outcomes in the monkeys. 
- The regression models gave more accurate predictions than the classification models, though I suspect it is due to the limited data the classification models are trained on. 
- The optimized models gave variable predictions and often did not perform as well as the minimally tuned (iterations and learning rate) models. 
- lymphocyte_predictor_2000 and dose_predictor_2000 work well with the data and are awaiting trial with new data

In all, it was shown that these models are scalable to the point that they can make de novo predictions which is clinically relevant for progressing personalized medicine. 
