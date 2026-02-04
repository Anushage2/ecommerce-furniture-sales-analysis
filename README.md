🪑 E-Commerce Furniture Sales Prediction (2024)
📌 Project Overview

This project focuses on predicting the number of furniture items sold (sold) using product-level attributes from an e-commerce dataset.
By applying data analysis, visualization, and machine learning techniques, the project demonstrates an end-to-end analytical workflow commonly used in real-world business scenarios.

The insights from this analysis can help e-commerce businesses:

Forecast product demand

Optimize pricing and discount strategies

Identify attributes of high-selling products

🎯 Objective

To build a regression model that predicts the number of units sold (sold) based on:

productTitle

price

originalPrice

tagText

🛠 Tech Stack

Python

pandas, NumPy

scikit-learn

matplotlib, seaborn

VS Code

📂 Project Structure
ecommerce-furniture-2024-analysis/
│
├── data/
│   └── ecommerce_furniture_dataset_2024.csv
│
├── src/
│   └── analysis.py
│
├── visuals/
│   ├── price_vs_sold.png
│   ├── original_price_vs_sold.png
│   ├── discount_vs_sold.png
│   ├── sold_distribution.png
│   └── feature_importance.png
│
├── requirements.txt
└── README.md

🔄 Project Workflow
1️⃣ Data Collection

Used an e-commerce furniture dataset from 2024 containing pricing, product descriptions, and sales volume.

2️⃣ Data Preprocessing

Removed currency symbols ($) and commas from price fields

Converted price columns to numeric format

Handled missing values safely

Cleaned text columns

3️⃣ Exploratory Data Analysis (EDA)

Created visualizations to understand relationships between variables:

Price vs Units Sold

Original Price vs Units Sold

Discount vs Units Sold

Distribution of Units Sold

4️⃣ Feature Engineering

Created a discount feature (originalPrice - price)

Encoded categorical variables (productTitle, tagText)

Prepared a final feature set for modeling

5️⃣ Model Selection & Training

Treated the problem as a regression task

Selected Random Forest Regressor for its ability to capture non-linear relationships

Split data into training and testing sets

6️⃣ Model Evaluation

Evaluated model performance using:

R² Score

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

Also visualized feature importance to understand which attributes most influence sales.

📊 Key Visualizations

The following visual insights were generated and saved in the visuals/ folder:

Price vs Units Sold

Original Price vs Units Sold

Discount vs Units Sold

Distribution of Units Sold

Feature Importance from ML Model

📈 Key Insights

Lower-priced and discounted products generally sell more units

Discounts have a positive impact on sales volume

Pricing-related features are among the strongest predictors of sales

Machine learning models can effectively estimate product demand

▶️ How to Run the Project
1. Install dependencies
pip install -r requirements.txt

2. Run the analysis
python src/analysis.py

3. Output

Model evaluation metrics printed in the terminal

Visualizations saved to the visuals/ folder

🧠 What This Project Demonstrates

Real-world data cleaning and preprocessing

Exploratory data analysis and storytelling with visuals

Feature engineering for machine learning

Regression modeling and evaluation

End-to-end analytical thinking
