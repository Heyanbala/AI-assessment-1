import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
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
    
def linear_regression_mf(data_pro):
    
    X = data_pro[['Bath', 'Beds', 'Sqr Ft', 'Longitude', 'Latitude', 'Lot Size', 'Age', 'Zipcode']]
    y = data_pro['Price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    #print("✔ Expanded features prepared for Linear Regression.")

    model = LinearRegression()
    model.fit(X_train, y_train)
    #print("✔ Linear Regression model trained (with more features).")

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n📌 Linear Regression Model Performance (with more features):")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"R-squared (R2): {r2:.2f}")

    return model, X_test, y_test, y_pred, mae, r2

def random_forest_mf(data_pro):
    X_new = data_pro[['Bath', 'Beds', 'Sqr Ft', 'Longitude', 'Latitude', 'Lot Size', 'Age', 'Zipcode']]
    y = data_pro['Price']

    X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(
        X_new, y, test_size=0.2, random_state=42)

    #print(f"Shape of new X_train: {X_train_new.shape}")
    #print(f"Shape of new X_test: {X_test_new.shape}")
    #print(f"Shape of new y_train: {y_train_new.shape}")
    #print(f"Shape of new y_test: {y_test_new.shape}")

    # Initialize and train model
    rf_model_new_features = RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1)
    
    rf_model_new_features.fit(X_train_new, y_train_new)

    y_pred_rf_new = rf_model_new_features.predict(X_test_new)
    
    mae_rf_new = mean_absolute_error(y_test_new, y_pred_rf_new)
    r2_rf_new = r2_score(y_test_new, y_pred_rf_new)

    print(f"\nRandom Forest Model Performance (with more features):")
    print(f"MAE: {mae_rf_new:.2f}")
    print(f"R2: {r2_rf_new:.2f}")

    return rf_model_new_features
"""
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
    model = LinearRegression()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    
    mae = mean_absolute_error(y_test,y_pred)
    r2 = r2_score(y_test,y_pred)
    
    return model, y_pred, mae, r2
    
""" 

"""
Performs K-Means clustering on house data to create price segments.
 -df (DataFrame): Cleaned house dataset
 -k_optimal (int): Number of clusters (default=3)
 -plot (bool): Whether to plot the results
    
"""  
def cluster_house_segments(data_pro, k_optimal=3, plot=True, elbow_plot=True):
    
    clustering_features = ['Price', 'Sqr Ft', 'Beds', 'Bath', 'Longitude', 'Latitude', 'Lot Size', 'Age', 'Zipcode']
    X_clustering = data_pro[clustering_features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clustering)
    X_scaled = pd.DataFrame(X_scaled, columns=clustering_features, index=data_pro.index)

    # graph elbow:
    if elbow_plot:
        wcss = []
        k_range = range(1,11)
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
            kmeans.fit(X_scaled)
            wcss.append(kmeans.inertia_)
        plt.figure(figsize=(10, 6))
        plt.plot(k_range, wcss, marker='o', linestyle='--')
        plt.title('Elbow method for K')
        plt.xlabel('Num of K')
        plt.ylabel('WCSS')       
        plt.grid(True)
        plt.show()
            
    kmeans = KMeans(n_clusters=k_optimal, random_state=42, n_init='auto') #K-Means clustering
    data_pro['Cluster'] = kmeans.fit_predict(X_scaled)
    
    

    #print(f"✔ K-Means clustering performed with {k_optimal} clusters.")

    cluster_segment_mapping = {2: 'Luxury', 0: 'Mid-range', 1: 'Budget'}  #Map to read
    data_pro['Segment'] = data_pro['Cluster'].map(cluster_segment_mapping)

    print("✔ Cluster labels mapped to segments.")
    print("Distribution of properties across segments:")
    print(data_pro['Segment'].value_counts())

    #Visualization and compare for that work fine or not
    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        sns.scatterplot(data=data_pro, x='Sqr Ft', y='Price', hue='Segment', palette='viridis', ax=axes[0])
        axes[0].set_title('Price vs. Square Feet by Segment')
        axes[0].set_xlabel('Square Feet')
        axes[0].set_ylabel('Price')

        sns.scatterplot(data=data_pro, x='Longitude', y='Latitude', hue='Segment', palette='viridis', ax=axes[1])
        axes[1].set_title('Property Location by Segment')
        axes[1].set_xlabel('Longitude')
        axes[1].set_ylabel('Latitude')

        plt.tight_layout()
        plt.show()

    return data_pro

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
    #split_pro(data_pro)
    """ here with 'Beds','Bath', 'Sqr Ft' vs 'Price does give values MAE are to high.
            - so , i move with all the processed data column and make best output.
            '"""
    #linear reg for house
    model, x_test, y_test,y_pred, mae, r2 = linear_regression_mf(data_pro)
    #random forest reg with more addition.
    model = random_forest_mf(data_pro)
    """ hera i like to move with randam forest reg than linear reg because of MAE values
            - random forest give better ans than linear reg"""
    
    #----------------------------------------------------------------------------------------
    #clustersection for house
    data_pro = cluster_house_segments(data_pro, k_optimal=3, plot=True)
    
    print("\nFirst 5 rows with new 'Cluster' and 'Segment':") #Inspect first rows
    print(data_pro[['Price', 'Sqr Ft', 'Cluster', 'Segment']].head())
        
if __name__ == "__main__":
    main()

