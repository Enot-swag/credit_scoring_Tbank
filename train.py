import joblib
import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score

data = pd.read_csv('data/scoring.csv')
# print(data.head())
x = data.drop(columns=['default']).values
y = data['default'].values
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
# print(x_train.shape, x_test.shape)
# print(y_train.shape, y_test.shape)

model = LogisticRegression(class_weight='balanced')
model.fit(x_train, y_train)

# y_pred = model.predict(x_test)
# precision = precision_score(y_test, y_pred)
# recall = recall_score(y_test, y_pred)

# print(f'Отказано: {y_pred.mean() * 100:.0f}%')
# print(f'Точность: {precision * 100:.0f}%')
# print(f'Полнота: {recall * 100:.0f}%')

joblib.dump(model, 'model.pkl')
