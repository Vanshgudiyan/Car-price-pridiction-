import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/cars.csv")

# ------------------- CLEANING -------------------

df = df[df['Price'] != 'Ask For Price']
df['Price'] = df['Price'].str.replace(',', '', regex=False)
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df = df[df['Price'].notnull()]
df['Price'] = df['Price'].astype(int)

df['kms_driven'] = df['kms_driven'].str.replace(' kms', '', regex=False)
df['kms_driven'] = df['kms_driven'].str.replace(',', '', regex=False)
df['kms_driven'] = pd.to_numeric(df['kms_driven'], errors='coerce')
df = df[df['kms_driven'].notnull()]
df['kms_driven'] = df['kms_driven'].astype(int)

df = df[df['year'].astype(str).str.isnumeric()]
df['year'] = df['year'].astype(int)

df = df.dropna()
df = df[['name', 'company', 'year', 'kms_driven', 'fuel_type', 'Price']]

# Remove outliers
df = df[df['Price'] < 6000000]
df = df[df['kms_driven'] < 200000]

df = df.reset_index(drop=True)

# ------------------- MODEL -------------------

X = df[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
y = df['Price']

# One Hot Encoding
ohe = OneHotEncoder(handle_unknown='ignore')

column_trans = ColumnTransformer([
    ('ohe', ohe, ['name', 'company', 'fuel_type'])
], remainder='passthrough')

# Model
model = LinearRegression()

# Pipeline
pipe = Pipeline([
    ('preprocess', column_trans),
    ('model', model)
])

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
pipe.fit(X_train, y_train)

# Predict
y_pred = pipe.predict(X_test)

# Score
print("✅ Model Accuracy (R2 Score):", r2_score(y_test, y_pred))

# Save model
pickle.dump(pipe, open('model.pkl', 'wb'))

print("✅ Model saved as model.pkl")