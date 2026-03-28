import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


df = pd.read_csv("Energy_consumption.csv")


df['Timestamp'] = pd.to_datetime(df['Timestamp'])


df['hour'] = df['Timestamp'].dt.hour
df['day'] = df['Timestamp'].dt.day
df['month'] = df['Timestamp'].dt.month


df.drop('Timestamp', axis=1, inplace=True)


df = pd.get_dummies(df, drop_first=True)


X = df.drop('EnergyConsumption', axis=1)
y = df['EnergyConsumption']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))


with open('linear_model.pkl', 'wb') as f:
    pickle.dump(model, f)


with open('columns.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

print("Model saved successfully!")