import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
from helper import load_data, analyze_data, save_outputs

def main():
    # Load the data
    data = load_data("houseprice.csv")
    
    # Analyze the data
    analyze_data(data)
    """
    if 'Price' in data.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(data['Price'].dropna(), bins=30, kde=True)
        plt.title('Distribution of House Prices')
        plt.xlabel('Price')
        plt.ylabel('Frequency')
        plt.show()
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap='coolwarm')
    plt.title("Correlation Matrix")
    plt.show()"""
    data.hist(figsize=(12, 10), bins = 50)
    plt.subtitle("All attributes distribution", fontsize=16)
    plt.show()
    
    # Save the processed data
    save_outputs(data, "processed_data.csv")
if __name__ == "__main__":
    main()  