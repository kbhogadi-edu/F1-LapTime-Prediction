import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import numpy as np


from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

import matplotlib.pyplot as plt



df = pd.read_csv("data/f1_cleaned.csv")


label_cols = [
    "Compound",
    "Team",
    "TrackStatus"
]

encoders = {}

for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le



X = df.drop("LapTime", axis=1)
y = df["LapTime"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)



lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(
    mean_squared_error(y_test, lr_pred)
)
lr_r2 = r2_score(
    y_test,
    lr_pred
)

print("\nLINEAR REGRESSION")
print("MAE:", lr_mae)
print("RMSE:", lr_rmse)
print("R2:", lr_r2)



rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_mae = mean_absolute_error(
    y_test,
    rf_pred
)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, rf_pred)
)

rf_r2 = r2_score(
    y_test,
    rf_pred
)

print("\nRANDOM FOREST")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2:", rf_r2)



importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)


importance.plot(
    x="Feature",
    y="Importance",
    kind="bar",
    legend=False,
    figsize=(10,5)
)

plt.title("Random Forest Feature Importance")
plt.ylabel("Importance Score")
plt.tight_layout()

plt.savefig("feature_importance.png")

plt.show()