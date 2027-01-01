# Step 1: Import required libraries 
import matplotlib.pyplot as plt
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
# Load Digits Dataset
digits = datasets.load_digits() 

# Step 2: Show a single sample image and its label 
print(f"This image represents the digit {digits.target[0]}") 
plt.imshow(digits.images[0], cmap=plt.cm.gray_r)
plt.title(f"Label: {digits.target[0]}")
plt.show()

# Step 3: Prepare the data
# Flatten 8x8 images into vectors of 64 elements
n_samples = len(digits.images)
data = digits.images.reshape((n_samples, -1))
 
# Step 4: Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    data,
    digits.target,
    test_size=0.2,
    random_state=42
)
 
# Step 5: Train a Support Vector Machine (SVM) classifier
model = svm.SVC(gamma=0.001)
model.fit(X_train, y_train)
print("Model trained successfully!") 

# Step 6: Make predictions on the test set 
predictions = model.predict(X_test)
 
# Step 7: Check accuracy score
accuracy = metrics.accuracy_score(y_test, predictions) 
print(f"Model Accuracy: {accuracy * 100:.2f}%")
 
# Step 8: Show a single prediction result
print("\nLet's test one sample prediction:") 
print(f"Actual digit: {y_test[0]}") 
print(f"Predicted digit: {predictions[0]}")
plt.imshow(X_test[0].reshape(8, 8), cmap=plt.cm.gray_r) 
plt.title(f"Predicted: {predictions[0]}")
plt.show()
 
