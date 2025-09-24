
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt
import seaborn as sns


dataset_path = "C:\\Users\\Lucky Infotech\\Desktop\\patels\\IRIS.csv"
print("Checking for dataset...")
print("Loading dataset...")
data = pd.read_csv(dataset_path)
print(data.head())
print(f"Dataset loaded successfully. Shape: {data.shape}")
print("Splitting dataset into training and testing sets...")

X = data.drop("species", axis=1)
y = data["species"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.7, random_state=42)
print(f"Splitting into training (30%) and testing (70%) completed.")
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

print("Training Random Forest model...")
model = RandomForestClassifier(n_estimators=30, max_depth=4, min_samples_split=3, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Model training completed.")

# ---------------- Model Evaluation ----------------
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Evaluation:\nAccuracy: {accuracy*100:.2f}%")
print(classification_report(y_test, y_pred))

importances = model.feature_importances_
print("\nFeature Importance values:")
for feature, importance in zip(X.columns, importances):
    print(f"{feature}: {importance:.4f}")

# ---------------- Graphs ----------------
plt.figure(figsize=(6,5))
sns.barplot(x=importances, y=X.columns, color="skyblue")
plt.title("Feature Importance")
plt.show()

plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ---------------- Input Ranges ----------------
input_ranges = {
    "sepal_length": (4.0, 8.0),
    "sepal_width": (2.0, 4.5),
    "petal_length": (1.0, 7.0),
    "petal_width": (0.1, 2.5)
}

# ---------------- GUI Functions ----------------
def predict_species():
    try:
        sepal_length = float(entry_sepal_length.get())
        sepal_width = float(entry_sepal_width.get())
        petal_length = float(entry_petal_length.get())
        petal_width = float(entry_petal_width.get())

        if not (input_ranges["sepal_length"][0] <= sepal_length <= input_ranges["sepal_length"][1]):
            raise ValueError("Sepal length out of range")
        if not (input_ranges["sepal_width"][0] <= sepal_width <= input_ranges["sepal_width"][1]):
            raise ValueError("Sepal width out of range")
        if not (input_ranges["petal_length"][0] <= petal_length <= input_ranges["petal_length"][1]):
            raise ValueError("Petal length out of range")
        if not (input_ranges["petal_width"][0] <= petal_width <= input_ranges["petal_width"][1]):
            raise ValueError("Petal width out of range")

        input_data = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                                  columns=["sepal_length","sepal_width","petal_length","petal_width"])
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        result_label.config(text=f"Predicted Species: {prediction}", fg="darkblue", bg="aliceblue")

        for widget in prob_frame.winfo_children():
            widget.destroy()

        for cls, prob in zip(model.classes_, probabilities):
            tk.Label(prob_frame, text=f"{cls}: {prob:.2f}", font=("Arial", 11, "bold"),
                     bg="lightblue", fg="black").pack(pady=2, fill="x")
    except ValueError as e:
        messagebox.showerror("Invalid Input", f"Error: {e}")
        for widget in prob_frame.winfo_children():
            widget.destroy()


def reset_fields():
    entry_sepal_length.delete(0, tk.END)
    entry_sepal_width.delete(0, tk.END)
    entry_petal_length.delete(0, tk.END)
    entry_petal_width.delete(0, tk.END)
    result_label.config(text="", bg="white")
    for widget in prob_frame.winfo_children():
        widget.destroy()

# ---------------- GUI ----------------
root = tk.Tk()
root.title("Iris Flower Classification")
root.configure(bg="white")
root.geometry("600x900")

frame = tk.Frame(root, padx=20, pady=20, relief="ridge", bd=4, bg="aliceblue")
frame.pack(padx=15, pady=15, fill="both", expand=True)

title_label = tk.Label(frame, text="Iris Flower Classifier", font=("Arial", 20, "bold"),
                       bg="aliceblue", fg="darkblue")
title_label.grid(row=0, column=0, columnspan=2, pady=15)

labels = ["Sepal Length (4-8 cm):", "Sepal Width (2-4.5 cm):",
          "Petal Length (1-7 cm):", "Petal Width (0.1-2.5 cm):"]
entries = []
for i, text in enumerate(labels):
    tk.Label(frame, text=text, font=("Arial", 12), bg="aliceblue", fg="black")\
        .grid(row=i+1, column=0, sticky="w", pady=8)
    entry = tk.Entry(frame, font=("Arial", 12), bd=2, relief="solid", bg="white")
    entry.grid(row=i+1, column=1, pady=8)
    entries.append(entry)

entry_sepal_length, entry_sepal_width, entry_petal_length, entry_petal_width = entries

predict_btn = tk.Button(frame, text="Predict Species", font=("Arial", 14, "bold"),
                        width=20, height=2, command=predict_species,
                        bg="green", fg="white", activebackground="darkgreen")
predict_btn.grid(row=5, column=0, columnspan=2, pady=10)

reset_btn = tk.Button(frame, text="Reset", font=("Arial", 14, "bold"),
                      width=20, height=2, command=reset_fields,
                      bg="red", fg="white", activebackground="darkred")
reset_btn.grid(row=6, column=0, columnspan=2, pady=10)

result_label = tk.Label(frame, text="", font=("Arial", 16, "bold"),
                        bg="white", fg="darkblue")
result_label.grid(row=7, column=0, columnspan=2, pady=15, sticky="nsew")

prob_frame = tk.Frame(frame, bg="aliceblue")
prob_frame.grid(row=8, column=0, columnspan=2, pady=10, sticky="nsew")

root.mainloop()
