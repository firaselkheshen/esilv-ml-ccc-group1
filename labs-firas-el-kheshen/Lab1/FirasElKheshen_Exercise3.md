# Exercise 3 Discussion Questions

## 1. Nature of the target variable

For student success, we predict 0 or 1, so it’s classification.  
For engine efficienvy,we predict a number, so it’s regrssion.

## 2.Problem formulation

Student success is classification because there are two possible outcomes.  
Engine efficiency is regresion because the result is a continuous value.  
We could turn efficiency into groups,but we would lose detail.

## 3.Choice of models

Classification and regression need  different models.  
Linear Regression does not work well for the engine data because the relationship is curved. (not linear)

## 4.Evaluation metrics

For classification, we can use accuracy, precision, recall, and F1-score.  
For regression,MSE or RMSE makes more sense.

## 5. Data representation and preprocessing

The way the data is shaped can affect which model works best.  
In regression, changing or ading features can help when the relationship is not linear .

## 6. V isualization

For classification,decision boundaries show how the classes are separated .  
For regression,curves show how the predicted value changes.