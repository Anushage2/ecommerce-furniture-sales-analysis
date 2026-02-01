import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# =========================
# 1. Data Collection
# =========================
df = pd.read_csv(r"C:\Users\safe\Desktop\ecommerce_furniture_2024_analysis\data\ecommerce_furniture_dataset_2024.csv")

# =========================
# 2. Data Preprocessing
# =========================

# Clean price columns
df['price'] = (
    df['price']
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
    .astype(float)
)

df['originalPrice'] = (
    df['originalPrice']
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
)

df['originalPrice'] = pd.to_numeric(df['originalPrice'], errors='coerce')
df['originalPrice'].fillna(df['price'], inplace=True)

# Clean text columns
df['productTitle'] = df['productTitle'].str.strip()
df['tagText'] = df['tagText'].fillna("None")

# =========================
# 3. Feature Engineering
# =========================

# Discount feature
df['discount'] = df['originalPrice'] - df['price']

# Encode categorical variables
le_title = LabelEncoder()
le_tag = LabelEncoder()

df['productTitle_enc'] = le_title.fit_transform(df['productTitle'])
df['tagText_enc'] = le_tag.fit_transform(df['tagText'])

# =========================
# 4. Exploratory Data Analysis (5 Visualizations)
# =========================

# 1️⃣ Price vs Units Sold
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x='price', y='sold')
plt.title("Price vs Units Sold")
plt.tight_layout()
plt.savefig("visuals/price_vs_sold.png")
plt.show()

# 2️⃣ Original Price vs Units Sold
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x='originalPrice', y='sold')
plt.title("Original Price vs Units Sold")
plt.tight_layout()
plt.savefig("visuals/original_price_vs_sold.png")
plt.show()

# 3️⃣ Discount vs Units Sold
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x='discount', y='sold')
plt.title("Discount Amount vs Units Sold")
plt.tight_layout()
plt.savefig("visuals/discount_vs_sold.png")
plt.show()

# 4️⃣ Distribution of Units Sold
plt.figure(figsize=(7, 5))
sns.histplot(df['sold'], bins=30, kde=True)
plt.title("Distribution of Units Sold")
plt.tight_layout()
plt.savefig("visuals/sold_distribution.png")
plt.show()

# =========================
# 5. Model Selection & Training
# =========================

X = df[
    ['price', 'originalPrice', 'discount',
     'productTitle_enc', 'tagText_enc']
]
y = df['sold']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 6. Model Evaluation
# =========================

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n📊 MODEL PERFORMANCE")
print(f"R² Score : {r2:.3f}")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")

# =========================
# 7. Feature Importance (5️⃣ Visualization)
# =========================

importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=features)
plt.title("Feature Importance - Furniture Sales Prediction")
plt.tight_layout()
plt.savefig("visuals/feature_importance.png")
plt.show()

print("\n✅ Analysis, Visualizations & Model Training Completed Successfully.")
