from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

#Step 1
iris = load_iris()
X = iris.data
y = iris.target

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:", iris.feature_names)
print("Class names:", iris.target_names)

#Step 2
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

#Step 3
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

#Step 4
y_pred = model.predict(X_test)
print("Actual classes:", y_test[:10])
print("Predicted classes:", y_pred[:10])

#Step 5
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
print("Test Accuracy:", accuracy)
print("Confusion Matrix:\n", cm)

#Step 6
joblib.dump(model, "model.joblib")
print("Saved model.joblib")

#Step 7
loaded_model = joblib.load("model.joblib")
print("Loaded model.joblib")
loaded_predictions = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, loaded_predictions)
print("Original model accuracy:", accuracy)
print("Loaded model accuracy:", loaded_accuracy)