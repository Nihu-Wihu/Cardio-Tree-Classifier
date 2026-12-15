# Cardiotree Classifier

<img width="607" height="309" alt="Screenshot2026-12-031 31 04PM" src="https://github.com/user-attachments/assets/ccffa292-b4d3-473f-a495-fe23c95b5e81" />

Demo --> https://github.com/Nihu-Wihu/Cardio-Tree-Classifier/archive/refs/heads/main.zip

A machine learning project that trains a Decision Tree Classifier on the **Indicators of Heart Disease** dataset to predict whether a patient has heart disease based on health and lifestyle factors.

### How to Run the Demo
1. Download and unzip the project using the **Demo** link above.
2. Open a terminal inside the unzipped `Cardio-Tree-Classifier-main` folder.
3. Install the required libraries and run the script:
   ```bash
   pip install -r requirements.txt
   python app.py
   ```
4. Follow the `Press Enter to continue.` prompts in the terminal to step through the data preprocessing, accuracy scores, decision tree rules, and feature importance chart.


### Project Features
This project:
- Cleans and encodes the dataset using label encoding (for binary and ordinal health categories) and one-hot encoding (for `Race`).
- Trains a `DecisionTreeClassifier` tuned with `max_depth=4` and `class_weight="balanced"`, using `random_state=42` for reproducible train/test splits.
- Prints the testing accuracy score, training accuracy score, and confusion matrix (`labels=[1, 0]`) to evaluate model performance and prevent overfitting.
- Outputs a reflection on applying Decision Trees to music streaming recommendations alongside key fairness and data-bias considerations.
- Displays a text representation of the Decision Tree's decision paths in the console.

### Extensions Completed
- **Feature Importance:** Calculated `clf.feature_importances_` and graphed each feature's impact with `matplotlib` to see which health factors drive predictions most, and tested how removing `random_state` affects model consistency.
- **Random Forest Classifier:** Tested an ensemble of 5 decision trees (`n_estimators=5`, `max_depth=2`, `class_weight="balanced"`) and visualized each tree with `plot_tree`.

### Attributions
- **Indicators of Heart Disease Dataset:** Uploaded on Kaggle by Kamil Pytlak (`https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease`).
- **Starter Code & Utilities (`GWCutilities.py`):** Provided by Girls Who Code.

---
### ← heartDisease_2020_sampling.csv
The sampled dataset containing health and lifestyle indicators used to train and test the classifier.

### ← GWCutilities.py
Helper functions (`labelEncoder`, `oneHotEncoder`, and `printTree`) used in `main.py`.
