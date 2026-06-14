import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("===================================")
print(" STUDENT RESULT PREDICTION SYSTEM ")
print("===================================")

# Load dataset
data = pd.read_csv("student_data.csv")

# Features and label
X = data[["Hours", "Attendance"]]
y = data["Result"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = DecisionTreeClassifier()

# Train
model.fit(X_train, y_train)

# Test prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# Loop for multiple predictions
while True:

    print("\nEnter Student Details")

    hours = int(input("Study Hours: "))
    attendance = int(input("Attendance: "))

    if attendance > 100:
        print("Invalid attendance!")
        continue

    prediction = model.predict([[hours, attendance]])

    print("\n===== RESULT =====")

    if prediction[0] == "Pass":
        print("Student is likely to PASS")
    else:
        print("Student is likely to FAIL")

    # Grade system
    if hours >= 7 and attendance >= 80:
        print("Predicted Grade: A")
    elif hours >= 5:
        print("Predicted Grade: B")
    else:
        print("Predicted Grade: C")

    choice = input("\nDo you want to predict again? (yes/no): ")

    if choice.lower() == "no":
        print("\nThank You!")
        break