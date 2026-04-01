import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

np.random.seed(42)
n = 1000

income = np.random.randint(20000, 100000, n)
expenses = np.random.randint(10000, 90000, n)
savings = income - expenses
debt = np.random.randint(0, 50000, n)

savings_ratio = savings / income
expense_ratio = expenses / income
debt_income_ratio = debt / income

stress = (savings_ratio < 0.2) & (debt_income_ratio > 0.3)
stress = stress.astype(int)

df = pd.DataFrame({
    'income': income,
    'expenses': expenses,
    'savings': savings,
    'debt': debt,
    'savings_ratio': savings_ratio,
    'expense_ratio': expense_ratio,
    'debt_income_ratio': debt_income_ratio,
    'stress': stress
})

X = df.drop('stress', axis=1)
y = df['stress']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

model = Sequential([
    Dense(64, activation='relu', input_shape=(X.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, batch_size=32)

model.save("model.keras")
joblib.dump(scaler, "scaler.pkl")

print("✅ Stress model ready")