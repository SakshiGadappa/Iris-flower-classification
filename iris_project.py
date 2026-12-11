"""
Iris Flower Classification Using Machine Learning
Algorithm: Logistic Regression
Run: python iris_project.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

# 1. Load the Iris dataset
iris = load_iris()

# 2. Create a Pandas DataFrame
df = pd.DataFrame(iris.data, columns=[
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
])

# 3. Add readable species names
df["species"] = [iris.target_names[i] for i in iris.target]

print("\nFirst 5 Rows:")
print(df.head())

print("\nShape of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSpecies Count:")
print(df["species"].value_counts())

# 4. Visualizations
plt.figure(figsize=(7, 5))
df["species"].value_counts().reindex(iris.target_names).plot(kind="bar")
plt.title("Number of Flowers in Each Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("species_bar_chart.png")
plt.show()

plt.figure(figsize=(7, 5))
plt.hist(df["sepal length (cm)"], bins=10, edgecolor="black")
plt.title("Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("sepal_length_histogram.png")
plt.show()

plt.figure(figsize=(7, 5))
for species in iris.target_names:
    subset = df[df["species"] == species]
    plt.scatter(subset["sepal length (cm)"], subset["petal length (cm)"], label=species)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.tight_layout()
plt.savefig("sepal_vs_petal_scatter.png")
plt.show()

# 5. Separate input features and target
X = iris.data
y = iris.target

# 6. Split data into 80% training and 20% testing (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=2, stratify=y
)

# 7. Build a pipeline: standardization + Logistic Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(max_iter=200))
])

# 8. Train the model
model.fit(X_train, y_train)

# 9. Predict test data
y_pred = model.predict(X_test)

# 10. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy, 4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Save confusion matrix image
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=iris.target_names, cmap="Blues"
)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 11. Save the complete trained pipeline
joblib.dump(model, "iris_model.pkl")
print("\nModel saved successfully as iris_model.pkl")

# 12. Example prediction
sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(sample)[0]
print("\nExample Input:", sample[0])
print("Predicted Flower:", iris.target_names[prediction])
