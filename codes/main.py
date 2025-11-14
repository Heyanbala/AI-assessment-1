import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from helper import load_data, analyze_data, save_outputs, save_graphs, copy_data


""" let visualize the correlation matrix
            - by using heatmap
            - it helps to identify the relationships
            - then pick features for modeling
            - it saves the graph in outputs/graphs folder"""
def correlation_pro(data_pro):
            
    numerical_columns = data_pro.select_dtypes(include=np.number).columns
    corr_matrix = data_pro[numerical_columns].corr()
    #print("\n corr_matrix:")
            
    #heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
    plt.title(' Correlation Matrix Heatmap')
    plt.show()
            
    # Graph of Price vs Bathrooms
    plt.figure(figsize=(10,6))
    sns.scatterplot(
        x='Bath',
        y='Price',
        data=data_pro,
        alpha=0.6)
    plt.title('Price Vs Number of Bathrooms')
    plt.xlabel('Number of Bathrooms')
    plt.ylabel('Price')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()
            
    # Graph of Price vs Bedrooms
    plt.figure(figsize=(10,6))
    sns.scatterplot(
        x='Beds',
        y='Price',
        data=data_pro,
        alpha=0.6)
    plt.title('Price Vs Number of Bedrooms')
    plt.xlabel('Number of Bathrooms')
    plt.ylabel('Price')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()
            
    # Graph of Price vs Sqr Ft
    plt.figure(figsize=(10,6))
    sns.scatterplot(
        x='Sqr Ft',
        y='Price',
        data=data_pro,
        alpha=0.6)
    plt.title('Price Vs Sqr Ft')
    plt.xlabel('Number of Sqr Ft')
    plt.ylabel('Price')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()
   
def split_pro(data_pro):
    x = data_pro[['Bath', 'Beds', 'Sqr Ft']]
    y = data_pro['Price']
    
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42)
    
    print(f" Shape of X_train: {x_train.shape}")
    print(f" Shape of X_test: {x_test.shape}")
    print(f" Shape of Y_train: {y_train.shape}")
    print(f" Shape of Y_test: {y_test.shape}")
    
def train_linear_regression(x_train,x_test,y_train,y_test):
    model = LinearRegression
    
    
def main():
   
    data = load_data("houseprice.csv")  # Load the data
    
    analyze_data(data) # Analyze the data
    
    #load the copy dataset
    houseprice_clean = copy_data(data)
    save_outputs(houseprice_clean, "processed_data.csv")  # Save the cleaned data
     
    # ------------------------------------------------------------------------------
     
    data_pro = load_data("processed_data.csv")  # Load the processed data
    analyze_data(data_pro) # Analyze the processed data
    
    houseprice_clean.hist(figsize=(12, 10), bins = 50) 
    plt.suptitle("All attributes distribution", fontsize=16)
    save_graphs("all_attributes_distribution")
    plt.show() # Show the histogram plot

    df_plot = data_pro.copy()
    df_plot['Sqr Ft'] = df_plot['Sqr Ft'].fillna(1).replace(0, 1) # Replace 0 with 1 to avoid division by zero if scaling

    price_vmin = df_plot['Price'].quantile(0.05)
    price_vmax = df_plot['Price'].quantile(0.95)
    
    plt.figure(figsize=(10, 7))
    df_plot.plot(kind="scatter", x="Longitude", y="Latitude", grid=True,
                s=df_plot["Sqr Ft"] / 10, label="Square Feet", # Scaling 'Sqr Ft' for point size
                c="Price", cmap="jet", colorbar=True,
                vmin = price_vmin, vmax = price_vmax,
                legend=True, sharex=False, ax=plt.gca()) # ax=plt.gca() ensures it plots on the current figure

    plt.title("Property Prices by Location (Size: Square Feet, Color: Price)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.show()
    
    #Visualize_correlations and scatterplots
    correlation_pro(data_pro)
    
    #Test and Train
    split_pro(data_pro)
        
if __name__ == "__main__":
    main()

from sklearn.linear_model import LinearRegression

# Initialize the Linear Regression model
model = LinearRegression()

# Train the model using the training data
model.fit(X_train, y_train)

print("Linear Regression model trained successfully.")

# Make predictions on the test set
y_pred = model.predict(X_test)

print("Predictions made on the test set.")

from sklearn.metrics import mean_absolute_error, r2_score

# Calculate Mean Absolute Error (MAE)
mae = mean_absolute_error(y_test, y_pred)

# Calculate R-squared (R2)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"R-squared (R2): {r2:.2f}")