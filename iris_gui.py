"""
Tkinter GUI for Iris Flower Classification.
First run iris_project.py to create iris_model.pkl.
Then run: python iris_gui.py
"""
import tkinter as tk
from tkinter import messagebox
import joblib

try:
    model = joblib.load("iris_model.pkl")
except FileNotFoundError:
    raise SystemExit("iris_model.pkl not found. Run python iris_project.py first.")

FLOWER_NAMES = ["Setosa", "Versicolor", "Virginica"]

def predict_flower():
    try:
        values = [
            float(sepal_length_entry.get()),
            float(sepal_width_entry.get()),
            float(petal_length_entry.get()),
            float(petal_width_entry.get())
        ]
        if any(value <= 0 for value in values):
            messagebox.showerror("Invalid Input", "Please enter positive measurements.")
            return

        prediction = int(model.predict([values])[0])
        messagebox.showinfo("Prediction Result", f"Predicted Flower: {FLOWER_NAMES[prediction]}")
    except ValueError:
        messagebox.showerror("Invalid Input", "Please enter valid numeric values in all fields.")

def clear_fields():
    for entry in entries:
        entry.delete(0, tk.END)

root = tk.Tk()
root.title("Iris Flower Classification")
root.geometry("560x520")
root.resizable(False, False)
root.configure(bg="#f2f2f2")

title = tk.Label(
    root, text="Iris Flower Classification",
    font=("Arial", 22, "bold"), bg="#f2f2f2", fg="#202020"
)
title.pack(pady=28)

form = tk.Frame(root, bg="#f2f2f2")
form.pack(pady=5)

labels = ["Sepal Length (cm)", "Sepal Width (cm)", "Petal Length (cm)", "Petal Width (cm)"]
entries = []

for row, label_text in enumerate(labels):
    label = tk.Label(form, text=label_text, font=("Arial", 12), bg="#f2f2f2")
    label.grid(row=row * 2, column=0, pady=(8, 3))
    entry = tk.Entry(form, font=("Arial", 12), width=22, justify="center")
    entry.grid(row=row * 2 + 1, column=0, ipady=5, pady=(0, 5))
    entries.append(entry)

sepal_length_entry, sepal_width_entry, petal_length_entry, petal_width_entry = entries

button_frame = tk.Frame(root, bg="#f2f2f2")
button_frame.pack(pady=22)

tk.Button(
    button_frame, text="Predict Flower", command=predict_flower,
    font=("Arial", 12, "bold"), width=16, bg="#d9eaf7"
).grid(row=0, column=0, padx=8)

tk.Button(
    button_frame, text="Clear", command=clear_fields,
    font=("Arial", 12), width=10
).grid(row=0, column=1, padx=8)

root.mainloop()
