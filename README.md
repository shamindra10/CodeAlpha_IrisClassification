# Iris Flower Classification (CodeAlpha, Task 1)
Classifies setosa, versicolor and virginica from four measurements, using the Iris data bundled with scikit-learn.

**Run:** `pip install -r requirements.txt` then `python main.py`

**Method:** stratified 80/20 split; four models compared by 5-fold cross-validation on the training data.

**Result:** KNN, 93.3% test accuracy (30 flowers). Setosa is perfectly separated; the two errors are virginica predicted as versicolor.
