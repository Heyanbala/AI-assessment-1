import os
import pandas as pd


"""Helper functions for loading and saving data.
    -it load the data in house priece.csv file from datas folder"""

def load_data(filename = "houseprice.csv"): # uncomment the line to wether to print load status and data shape
    base_dir = os.path.dirname(os.path.abspath(__file__))  #current file directory
    file_path = os.path.join(base_dir, "../datas", filename)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {filename} does not exist in the datas directory.")
    
    data = pd.read_csv(file_path)
    # print(f"Data loaded successfully from {file_path}") 
    # print(f"Data shape: {data.shape[0]} rows and {data.shape[1]} columns") 
    return data


"""Helper function to save processed data to CSV and JSON formats.
    -it saves the processed data in processed_data.csv, .json file in outputs folder
    -if folder is not  there it will create it and then save the file"""
    
def save_outputs(data, filename = "processed_data.csv"): 
    output_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(output_dir, exist_ok=True)
    
    file_path = os.path.join(output_dir, "../datas", filename)
    json_path = os.path.join(output_dir, f'{filename}.json')
    
    data.to_csv(file_path, index=False)
    print(f"Data saved successfully to {file_path}")
    data.to_json(json_path,orient='records', indent=3)
    print(f"Data also saved successfully to {json_path}")
    
def analyze_data(data):
    print("\n basicinfo:")
    data.info()
    
    print("\n summary statistics:")
    print(data.describe())
    
    print("\n missing values per column:")
    print(data.isnull().sum())
    
    