# Car Price Prediction Problem
<p>In this article, we are going to discuss two important models namely <strong>Linear Regression</strong> and <strong>Decision Tree Regression</strong> 
that can be used for predicting the car prices in a given dataset. The entire notebook is available at GITHUB.
</p>

<p>The machine learning model preparation follows these simple steps as narrated below,</p>

<ul><li>Importing the libraries &amp; loading the data</li><li>Data Analysis</li><li>Model Selection</li><li>Data preparation (data cleaning &amp; modification)</li><li>Feature Engineering</li><li>Model Fitting</li><li>Model Prediction</li><li>Model Accuracy</li><li>Comparing the models</li></ul>

## Importing the libraries &amp; Loading the data

<p>We have taken a dataset from Kaggle and the dataset can be downloaded from here - <a href="http://bit.ly/car-priceCSV">CarPrice.csv</a></p>

<p>We will be needing basic libraries in python like <strong>NumPy</strong> &amp; <strong>Pandas</strong> and for the data analysis and visualization purpose, we will be using <strong>Matplotlib</strong> and <strong>Seaborn</strong>.</p>

<p>For uploading the data we will be using <strong>pd.read_csv</strong> method as the dataset is in CSV(comma separated value) format.</p>


```python
# importing the library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['figure.figsize'] = (20.0, 10.0)

# importing the data
data = pd.read_csv("car_price_assignment.csv")
```
## Data Analysis
<p>Data analysis is a crucial part of any Machine Learning model. We will be doing a brief analysis (including visual analysis) of the dataset that has been provided to us.</p>

```python
# method to get the required info out about the data
data.info()

# method to describe the data
data.describe()
```

<p><strong>Interpreting the output</strong></p>

<p>As seen in the above Notebook, our dataset has <strong>26</strong> columns having a distribution of <strong>8</strong> float64 entries, <strong>8</strong> int64 entries and <strong>10</strong> objects. There is a total of <strong>205</strong> entries in each column and it can be concluded that the columns are non-empty.</p>

<p>One important thing to notice, the mean price of the car is <strong>13276.710571</strong>, having a standard deviation of <strong>7988.852332</strong>.</p>

<p>The price range is concentrated more in the 5000 - 20000 region and to check the outliers in the price column, we can use <strong>boxplots</strong>.</p>

<p>To get the correlation among the columns of the dataset we are going to use <strong>heatmap</strong>.</p>

## Model Selection
<p>As we can see, we have a number of features and our target is to predict the price. It can be evident from the above analysis that we can proceed with <strong>Multiple Linear Regression</strong> models in order to predict the prices of the cars.</p>

<p>For the MLR model, we may have many model choices but <strong>Linear Regression</strong> and <strong>Decision Tree Regressions</strong> are two of the best model to be used in this use case for predicting the price.</p>

## Data preparation (data cleaning &amp; modification)

<p>To prepare the data for the model we need to select our features for the MLR. The main question that arises here is, how to select the features? Features must be selected in accordance with the correlation of a column variable with the target variable. The more the correlation the better feature it can be, but we need to look into the correlation of a feature with other features as well because a strong correlation of a feature with others features may give rise to prediction problems.</p>

<p>In accordance with the heatmap, we may select some features as below, for our dataset,</p>

```python
reg_features = ['wheelbase','carlength','carwidth','horsepower','curbweight','enginesize','citympg','highwaympg']
reg_target = ['price']
```

## Feature Engineering
<p>Anyone having a good knowledge of vehicle mechanics may generate few new features by using some core concepts. For example, as we can see in the column, we have two features namely, <strong>horsepower</strong> and <strong>peakrpm</strong>.  A new feature named <strong>torque</strong> may be derived using the following formula,</p>

```python
data['torque'] = (data['horsepower']*5252)/data['peakrpm']
```

<p>The new feature <strong>torque</strong> has a very good positive correlation with the target column <strong>price</strong>.</p>

<p>Several more features like fuel efficiency etc can be derived from the dataset but we will be limiting ourselves to only one feature as our aim is to understand the model.</p>

## Model Fitting

### Linear Regression Model

<p>For the linear regression model we are going to take the help of the <strong>sklearn </strong>library in python. The entire code can be described below,</p>

```python
# importing a method to split the data into train and test set
from sklearn.model_selection import train_test_split

# using the method to split the data into train and test data(70-30 format)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)

# importing the linear regression model (inbuilt)
from sklearn.linear_model import LinearRegression

# creating a linear regression object
lm = LinearRegression()

# fitting the model with the training data
lm.fit(X_train,y_train)
```

### Decision Tree Regression Model
<p>For the decision tree regression model, we are going to take the help of the <strong>sklearn </strong>library in python. The entire code can be described below,</p>

```python
# importing the decision tree regressor from sklearn
from sklearn.tree import DecisionTreeRegressor  
  
# create a decision tree regressor object 
regressor = DecisionTreeRegressor(random_state = 3)  
  
# fit the regressor with training data
regressor.fit(X_train, y_train) 
```

## Model Predictions
<p>To predict the output, we need to run our trained model on the test dataset and get the predicted data in order to check the model accuracy, this can be done as below,</p>

```python
# generating the predictions of the Linear Regression model
predictions = lm.predict(X_test)

# generating the predictions of the Decision Tree Regression Model
y_pred = regressor.predict(X_test)
```

## Model Accuracy
<p>This part of a model building is equally important because after checking the accuracy we may do some more feature engineering or data manipulation in order to get the accuracy better.</p>

<p>To check the accuracy normally we use <strong>metrics</strong> methods that are defined in the <strong>sklearn</strong> library of python.</p>

```python
# importing the metrics methods 
from sklearn import metrics

# printing the mean absolute error
print('MAE:', metrics.mean_absolute_error(y_test, predictions))

# printing the mean square error
print('MSE:', metrics.mean_squared_error(y_test, predictions))

# printing the root mean square error
print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, predictions)))
```

<p>The model fitting of the regression models can be checked by using a scatterplot.</p>

## Comparing The Models
<p>The Root Mean Square Error metrics can be used as an accuracy comparator for any two Regression models. For a certain data model the lower the RMSE value is the better prediction it gives.</p>

<p>From the above two models we have got the following RMSE output,</p>

<p>For the Linear Regression Model -  <strong>3363.3345325181976</strong></p>

<p>For the Decision Tree Regression Model - <strong>2330.660260354084</strong></p>

<p>So, the decision tree model can provide us with better prediction as evident from the above RMSE scores.</p>

**[This article is contributed by <a href="https://www.linkedin.com/in/abhijit-tripathy-415912187/">Abhijit Tripathy</a>, Python &amp; ML Developer]**
