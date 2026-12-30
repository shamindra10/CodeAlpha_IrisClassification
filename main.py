"""Task 1: classify Iris species from flower measurements."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}
# Choose the model with cross-validation on training data only
scores = {n: cross_val_score(m, X_train, y_train, cv=5).mean() for n, m in models.items()}
for name, score in scores.items():
    print(f"{name}: CV accuracy = {score:.3f}")
best = max(scores, key=scores.get)
pred = models[best].fit(X_train, y_train).predict(X_test)
print(f"\nBest model: {best}\nTest accuracy: {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, target_names=iris.target_names))

ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=iris.target_names)
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()
plt.scatter(iris.data[:, 2], iris.data[:, 3], c=iris.target)
plt.xlabel(iris.feature_names[2])
plt.ylabel(iris.feature_names[3])
plt.title("Petal measurements by species")
plt.savefig("outputs/petals.png")
