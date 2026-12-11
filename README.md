# Iris Flower Classification Using Machine Learning

A beginner-friendly machine learning project that predicts the species of an Iris flower using four measurements and Logistic Regression.

## Features
- Loads the built-in Iris dataset from Scikit-learn (150 samples).
- Explores the data using Pandas.
- Checks missing values and displays statistical summaries.
- Creates a species bar chart, sepal-length histogram, and scatter plot.
- Uses an 80:20 stratified train-test split.
- Uses StandardScaler and Logistic Regression.
- Evaluates the model using accuracy, confusion matrix, precision, recall, and F1-score.
- Saves the trained pipeline as `iris_model.pkl`.
- Provides a Tkinter desktop GUI for flower prediction.

## Requirements
Python 3.9 or later is recommended.

## Setup (Windows / VS Code)
1. Extract this project folder.
2. Open the folder in VS Code.
3. Open Terminal in VS Code.
4. (Optional but recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

5. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

6. Run the analysis, train the model, and create the saved model file:

   ```bash
   python iris_project.py
   ```

   The script displays the graphs and creates `iris_model.pkl` and PNG graph files in the project folder.

7. Run the GUI:

   ```bash
   python iris_gui.py
   ```

## GUI test example
- Sepal Length: `5.1`
- Sepal Width: `3.5`
- Petal Length: `1.4`
- Petal Width: `0.2`

Expected prediction: **Setosa**

## Project files
- `iris_project.py` — data exploration, visualization, training, evaluation, and model saving.
- `iris_gui.py` — Tkinter user interface.
- `requirements.txt` — required Python packages.
- `iris_model.pkl` — trained model (created by running `iris_project.py`).

## Notes
The exact accuracy depends on the train-test split and library versions. The included stratified split uses `random_state=2`; the expected test accuracy for this setup is 100% on the Iris dataset. A test-set score is not a guarantee of performance on every future dataset.
