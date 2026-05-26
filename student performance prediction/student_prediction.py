import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data = pd.read_csv("student_data.csv")
print("\nFirst 5 Rows:\n")
print(data.head())
data = pd.get_dummies(data, drop_first=True)
data['Performance'] = data['G3'].apply(lambda x: 1 if x >= 10 else 0)
X = data.drop(['Performance', 'G3'], axis=1)
y = data['Performance']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
sample = X.iloc[0:1]
prediction = model.predict(sample)
print("\nSample Student Prediction:")
if prediction[0] == 1:
    print("Pass")
else:
    print("Fail")