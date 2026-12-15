import pandas as pd
import GWCutilities as util

pd.set_option('display.max_columns', None)
pd.set_option('max_colwidth', None)

print("\n-----\n")

#Create a variable to read the dataset
df = pd.read_csv("heartDisease_2020_sampling.csv")

print(
    "We will be performing data analysis on this Indicators of Heart Disease Dataset. Here is a sample of it: \n"
)

#Print the dataset's first five rows
print(df.head())

input("\n Press Enter to continue.\n")



#Data Cleaning
#Label encode the dataset
label_cols = [col for col in [
    "HeartDisease",
    "Smoking",
    "AlcoholDrinking",
    "Stroke",
    "DiffWalking",
    "Sex",
    "AgeCategory",
    "Diabetic",
    "PhysicalActivity",
    "GenHealth",
    "Asthma",
    "KidneyDisease",
    "SkinCancer"
] if col in df.columns]

df = util.labelEncoder(df, label_cols)

print("\nHere is a preview of the dataset after label encoding. \n")
print(df.head())

input("\nPress Enter to continue.\n")

#One hot encode the dataset
df = util.oneHotEncoder(df, ["Race"])

print(
    "\nHere is a preview of the dataset after one hot encoding. This will be the dataset used for data analysis: \n"
)
print(df.head())

input("\nPress Enter to continue.\n")



#Creates and trains Decision Tree Model
from sklearn.model_selection import train_test_split

X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

from sklearn.tree import DecisionTreeClassifier

clf = DecisionTreeClassifier(max_depth=4, class_weight="balanced")
clf = clf.fit(X_train, y_train)

#Test the model with the testing data set and prints accuracy score
test_predictions = clf.predict(X_test)

from sklearn.metrics import accuracy_score

test_acc = accuracy_score(y_test, test_predictions)
print("The accuracy with the testing data set of the Decision Tree is: " + str(test_acc))

#Prints the confusion matrix
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, test_predictions, labels=[1, 0])
print("The confusion matrix of the tree is: ")
print(cm)

#Test the model with the training data set and prints accuracy score
train_predictions = clf.predict(X_train)
train_acc = accuracy_score(y_train, train_predictions)
print("The accuracy with the training data set of the Decision Tree is: " + str(train_acc))

input("\nPress Enter to continue.\n")



#Prints another application of Decision Trees and considerations
print("\nBelow is another application of decision trees and considerations for using them:\n")
print("Application (Music & Streaming): A music streaming service can use a Decision Tree to recommend new songs or playlists to listeners based on features like tempo, genre, skip rate, and time of day.")
print("Three factors to be careful of so the model performs fairly:")
print("1. Representation & Bias in Training Data: If the training dataset mostly contains mainstream pop songs, the model will under-recommend independent or diverse artists.")
print("2. Balancing Class Weights & Edge Cases: If a user rarely hits 'Like' compared to skipping tracks, unadjusted class weights could cause the tree to predict 'Dislike' for almost every song.")
print("3. Overfitting (Max Depth): Setting max_depth too high makes the tree memorize past listening habits instead of generalizing well to new music.")


#Prints a text representation of the Decision Tree
print("\nBelow is a text representation of how the Decision Tree makes choices:\n")
util.printTree(clf, X.columns)

input("\nPress Enter to continue.\n")

#Examine and explore feature importance
feature_importance = pd.DataFrame(clf.feature_importances_, index=X.columns)
print(feature_importance)

import matplotlib.pyplot as plt
feature_importance.plot(kind='bar', title='Feature Importance')
plt.show()
