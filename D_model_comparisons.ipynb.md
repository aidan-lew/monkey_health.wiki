# Compare & Pipeline Other ML Models
## Purpose
***To test the efficacy of ElasticNet and XGBoost model predictions and compare them to each other and to the CatBoost models***

## Methods 
1. ElasticNet

`ElasticNet` is a `scikit-learn` linear regressor that has been used for biomarker prediction in previous studies. What makes `ElasticNet` unique is that the model "regularizes" by including penalties (L1, L2) into the training loss function. Essentially, this regularization makes the model more effective at training. Despite the differences between `ElasticNet` and `CatBoost`, the pipeline for `ElasticNet` can be made very similar. However, a major drawback to `ElasticNet` is that it cannot process categorical features or `None` type data (like NaN). 

Below are the functions for the `ElasticNet` pipeline and cycler,

A. Foundational Functions
```
def elnet_data_setup (df): 
    ### Data Setup ###
    
    (train_df, test_df)= df, df 
    
    #data labeling
    global X, y, ylabel
    ylabel = input('Target Feature Column:')  
    y = df[ylabel]
    X = df.drop(['ID',ylabel],axis=1)
    
    #put data into pool
    global pool
    pool = Pool(data=X, label=y)
    
    #train tesr split - 30% test
    test_size = 0.3
    data= train_test_split(X, y, test_size=test_size, random_state=0)

    #The order of this matters#
    global  X_train, X_validation, y_train, y_validation
    X_train, X_validation, y_train, y_validation= data
    
    global train_pool
    train_pool = Pool(
        data = X_train,
        label = y_train,
    )
    
    global validation_pool
    validation_pool = Pool(
        data = X_validation,
        label = y_validation,
    )
```
```
def elnet_predict_and_plot(model, X_validation, y_validation, y):
    
    ### Predictions ###
    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    
    ### Plotting ###
    # Plot the predictions
    fig, ax = plt.subplots()
    ax.scatter(y_validation, a_df, c='r')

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
    ax.set_title(plot_title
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
    plt.savefig("%s.pdf" % fig_name, dpi=900, bbox_inches='tight')
```

B. Pipeline
```
def elnet_pipeline (df):
    elnet_data_setup(df)
    
    model = ElasticNet(alpha=1.0, l1_ratio=0.5)
    model.fit(X_train, y_train)
    
    elnet_predict_and_plot(model, X_validation, y_validation, y)
```

C. Cycler
```
def elnet_cycler_pred_plotter (model, X_validation, y_validation, y):
        
    ### Predictions ###
    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    
    ### Plotting ###
    # Plot the predictions
    fig, ax = plt.subplots()
    ax.scatter(y_validation, a_df, c='r')

    ax.plot([y.min(), y.max()], [y.min(), y.max()], 
            'k-', 
            linewidth=1, 
            markersize=120
    )
    
    #Plot axis titles
    ax.set_xlabel('Actual {}'.format(str(ylabel)))
    ax.set_ylabel('Predicted {}'.format(str(ylabel)))

    #Title of the plot
    ax.set_title(ylabel,
                 fontsize=15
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
```
```
def elnet_cycler (df):
    
    avoid_list = ['ID', 'IRRAD', 'SEX', 'DAYS_SINCE_IRRAD', 'MONTHS_SINCE_IRRAD', 'MONTHS AT IRRAD']
    
    for (columnName, columnData) in df.iteritems():
        if columnName in    avoid_list:
            continue
        else:     
            ### Data Setup ###

            (train_df, test_df)= df, df 

            #data labeling
            global ylabel
            ylabel = columnName
            y = df[ylabel]
            X = df.drop(['ID',ylabel],axis=1)


            #put data into pool
            global pool
            pool = Pool(data=X, label=y)

            #train tesr split
            #test_size = float(input('Test Size'))
            global data
            test_size = 0.3
            data= train_test_split(X, y, test_size=test_size, random_state=0)

            #The order of this matters#
            global  X_train, X_validation, y_train, y_validation
            X_train, X_validation, y_train, y_validation= data

            global train_pool
            train_pool = Pool(
                data = X_train,
                label = y_train
            )

            global validation_pool
            validation_pool = Pool(
                data = X_validation,
                label = y_validation
            )

            global model
            model = ElasticNet(alpha=1.0, l1_ratio=0.5)
            model.fit(X_train, y_train)

            elnet_cycler_pred_plotter (model, X_validation, y_validation, y)
```

2. XGBoost

`XGBoost` is a prevalent gradient boosting ML model similar to `CatBoost` but without the capability of endogenously processing categorical features. Thus, XGBoost was able to be pipelined extremely similar to the `CatBoost` pipelines (both regression and classification) cycler. The code for the different functions are delineated below and can be modified to allow for more user input/customization. 

A. Foundational functions

Note: the `CatBoost pool()` method is used to allow for direct comparison and because it works well. 
```
def xgb_data_setup (df):
    
    ### Data Setup ###
    
    (train_df, test_df)= df, df 
    
    #data labeling
    global X, y, ylabel
    ylabel = input('Target Feature Column:')  
    y = df[ylabel]
    X = df.drop(['ID',ylabel],axis=1)
    
    #put data into pool
    global pool
    pool = Pool(data=X, label=y)
    
    #train tesr split - 30% test
    test_size = 0.3
    data= train_test_split(X, y, test_size=test_size, random_state=0)

    #The order of this matters#
    global  X_train, X_validation, y_train, y_validation
    X_train, X_validation, y_train, y_validation= data
    
    global train_pool
    train_pool = Pool(
        data = X_train,
        label = y_train,
    )
    
    global validation_pool
    validation_pool = Pool(
        data = X_validation,
        label = y_validation,
    )

```

```
def xgb_predict_and_plot(model, X_validation, y_validation, y):
    
    ### Predictions ###
    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    
    ### Plotting ###
    # Plot the predictions
    fig, ax = plt.subplots()
    ax.scatter(y_validation, a_df, c='m')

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
    ax.set_title(plot_title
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
    plt.savefig("%s.pdf" % fig_name, dpi=900, bbox_inches='tight')
    
    
```
B. Pipelines
```
def xgb_pipeline (df):
    
    xgb_data_setup (df)
    
    model = xgb.XGBRegressor(objective ='reg:squarederror', n_estimators = 10)
    model.fit(X_train, y_train)
    
    xgb_predict_and_plot(model, X_validation, y_validation, y)

```
```
def xgb_classifier_pipeline (df):
    xgb_data_setup (df)
    
    model = xgb.XGBClassifier(objective='binary:logistic',
                  n_estimators = 10, seed = 123)
  
    # Fitting the model
    model.fit(X_train, y_train)
    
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
C. Cycler 
```
def xgb_cycler_pred_plotter (model, X_validation, y_validation, y):
        
    ### Predictions ###
    a = model.predict(X_validation)
    a_df = pd.DataFrame(a)
    
    ### Plotting ###
    # Plot the predictions
    fig, ax = plt.subplots()
    ax.scatter(y_validation, a_df, c='m')

    ax.plot([y.min(), y.max()], [y.min(), y.max()], 
            'k-', 
            linewidth=1, 
            markersize=120
    )
    
    #Plot axis titles
    ax.set_xlabel('Actual {}'.format(str(ylabel)))
    ax.set_ylabel('Predicted {}'.format(str(ylabel)))

    #Title of the plot
    ax.set_title(ylabel,
                 fontsize=15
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
    

```
```
def xgb_cylcer (df):
        
    avoid_list = ['ID', 'IRRAD', 'SEX', 'DAYS_SINCE_IRRAD', 'MONTHS_SINCE_IRRAD', 'MONTHS AT IRRAD']
    
    for (columnName, columnData) in df.iteritems():
        if columnName in    avoid_list:
            continue
        else:     
            ### Data Setup ###

            (train_df, test_df)= df, df 

            #data labeling
            global ylabel
            ylabel = columnName
            y = df[ylabel]
            X = df.drop(['ID',ylabel],axis=1)


            #put data into pool
            global pool
            pool = Pool(data=X, label=y)

            #train tesr split
            #test_size = float(input('Test Size'))
            global data
            test_size = 0.3
            data= train_test_split(X, y, test_size=test_size, random_state=0)

            #The order of this matters#
            global  X_train, X_validation, y_train, y_validation
            X_train, X_validation, y_train, y_validation= data

            global train_pool
            train_pool = Pool(
                data = X_train,
                label = y_train
            )

            global validation_pool
            validation_pool = Pool(
                data = X_validation,
                label = y_validation
            )

            global model
            model = xgb.XGBRegressor(objective ='reg:squarederror', n_estimators = 10)
            model.fit(X_train, y_train)

            xgb_cycler_pred_plotter (model, X_validation, y_validation, y)
```

## Findings
The `ElasticNet` and `XGBoost` models performed comparable to each other and with the `CatBoost` models even with minimal tuning. However, from a development standpoint, `ElasticNet` is extremely limited by not being able to train on categorical features and `None` type datapoints. It was also not apparent how to use `ElasticNet` for classification problems and thus, `ElasticNet` should be used within the context of simple, numeric regressions. 

`XGBoost` was able to train on more data than `ElasticNet` and also has a built-in classification function, but still remained less scalable than the `CatBoost` models as `XGBoost` needs to have categorical features be transformed into "dummy variables" in order to train on them. This transformation is not a huge issue, but a considerable one when trying to scale the models for general use.