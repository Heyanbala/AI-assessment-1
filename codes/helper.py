import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

"""Helper functions for loading and saving data.
    -it load the data in house priece.csv file from datas folder"""
def load_data(filename = "houseprice.csv"): # uncomment the line to wether to print load status and data shape
    base_dir = os.path.dirname(os.path.abspath(__file__))  #current file directory
    file_path = os.path.join(base_dir, "../datas", filename)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {filename} does not exist in the datas directory.")
    
    data = pd.read_csv(file_path)
    print(f"Data loaded successfully from {file_path}") 
    print(f"Data shape: {data.shape[0]} rows and {data.shape[1]} columns") 
    return data

"""Helper function to save processed data to CSV and JSON formats.
    -it saves the processed data in processed_data.csv, .json file in outputs folder
    -if folder is not  there it will create it and then save the file""" 
def save_outputs(data, filename = "processed_data.csv"): 
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "../outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    file_path = os.path.join(output_dir, "../datas", filename)
    json_path = os.path.join(output_dir, f'{filename}.json')
    
    data.to_csv(file_path, index=False)
    print(f"Data saved successfully to {file_path}")
    data.to_json(json_path,orient='records', indent=3)
    print(f"Data also saved successfully to {json_path}")

"""Helper function to perform basic data analysis.
    -it provides basicinfo, summary statistics, missing values per column"""    
def analyze_data(data):
    print("\n basicinfo:")
    data.info()
    
    print("\n summary statistics:")
    print(data.describe())
    
    print("\n missing values per column:")
    print(data.isnull().sum())
    
    print("\n checking rows with missing zipcode values:")
    missing_zip = data[data['Zipcode'].isnull()]
    print(missing_zip.shape)
    print(missing_zip.head(3))
    
    print("\n checking columns 'price':")
    data.info()
    print(data['Price'].unique())
    
"""Helper function to save graphs to the outputs/graphs directory.
    -it saves the graphs in outputs/graphs folder
    -if folder is not  there it will create it and then save the graph""" 
def save_graphs(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    graphs_dir = os.path.join(base_dir, "../outputs/graphs")
    os.makedirs(graphs_dir, exist_ok=True) 
    
    path = os.path.join(graphs_dir, fig_id + "." + fig_extension)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)
    print(f"Graph saved successfully to {path}")

def copy_data(data):
    data = data.copy()
    #filling out missing Zipcode based on city
    fill_zipcode = data['Zipcode'].mode()[0]
    
    def fill_zipcode_group(series):
        if not series.mode().empty:
            return series.fillna(series.mode()[0] if not series.mode().empty else series.median())
        else:
            return series.fillna(fill_zipcode)
    data['zipcode'] = data.groupby('City')['Zipcode'].transform(fill_zipcode)
    print(f"\n Filled missing Zipcode values based on city.")
    
    #deleting columns: address, address full,city,state,lasSoldyear,lastPricesold
    drop_columns = ['Address', 'Address Full', 'City', 'State', 'Last Sold Year', 'Last Sold For']
    data = data.drop(columns =[col for col in drop_columns if col in data.columns], inplace=True)
    print(f"\n Dropped columns: {drop_columns}")
    
    #finding the unique values in 'price': $123,456+, Contact for Price
    num_columns = ['Price', 'sqr Ft', 'lot Size', 'Beds', 'Bath', 'Year Built']
    for col in num_columns:
        data[col] = (
            data[col]
            .astype(str)
            .str.replace(',', '', regex=True)
            .str.replace('$', '', regex=True)
            .str.strip()
        )
    invalid_price_patterns = ['Contact', 'For', 'Estimate', r'\+$']
    mask_invalid_price = data['Price'].str.lower().str.contains('|'.join(invalid_price_patterns), na=False)
    invalid_count = mask_invalid_price.sum()
    
    if invalid_count > 0:
        data = data[~mask_invalid_price]
        print(f"\n Removed {invalid_count} rows with invalid Price entries.")
    for col in num_columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')
        
    drop_before = len(data)
    data = data.dropna(subset=['Price'],inplace= True)
    drop_after = len(data)
    #print(f"\n Dropped {drop_before - drop_after} rows with mising or invalid values.)
    
    data.fillna(data.median(numeric_only=True), inplace=True)
    print(f"\n Filled remaining missing values with median of respective columns.")
    
    data['Age'] = 2025 - data['Year Built']
    print(f"\n Created new column 'Age' based on 'Year Built'.")
    
    # Ensure 'Zipcode' is numeric
    data['Zipcode'] = pd.to_numeric(data['Zipcode'], errors='coerce')
    data['zipcode'].fillna(data['Zipcode'].median(), inplace=True)
    
    print(f" final cleaned dataset: {data.shape[0]} rows and {data.shape[1]} columns")
    return data
    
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
    plt.show()
"""
