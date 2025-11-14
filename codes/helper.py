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
"""Helper function to clean and preprocess the data.
    -it cleans the data by handling missing values, removing unnecessary columns, and converting data types as needed"""
def copy_data(data):
    columns_to_drop = ['Last Sold For', 'Last Sold Year', 'Address', 'Address Full']
    df = data.drop(columns=columns_to_drop)

    print(f"Dropped columns: {', '.join(columns_to_drop)}")
    print("\nDataFrame information after dropping columns:")
    df.info()
    
    missing_values = df.isnull().sum()
    missing_percentage = (missing_values / len(df)) * 100

    missing_info = pd.DataFrame({
        'Missing Count': missing_values,
        'Missing Percentage': missing_percentage
    })

    print(missing_info[missing_info['Missing Count'] > 0].sort_values(by='Missing Percentage', ascending=False))
    
    df['Price'] = df['Price'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

    print("Data type of 'Price' column after cleaning and conversion:")
    print(df['Price'].dtype)
    
    df['Sqr Ft'] = df['Sqr Ft'].astype(str).str.replace(' sqft', '', regex=False).str.replace(',', '', regex=False)
    df['Sqr Ft'] = pd.to_numeric(df['Sqr Ft'], errors='coerce')

    print("Data type of 'Sqr Ft' column after cleaning and conversion:")
    print(df['Sqr Ft'].dtype)
    
    df['Lot Size'] = df['Lot Size'].astype(str).str.replace(' sqft', '', regex=False).str.replace(',', '', regex=False)
    df['Lot Size'] = pd.to_numeric(df['Lot Size'], errors='coerce')

    print("Data type of 'Lot Size' column after cleaning and conversion:")
    print(df['Lot Size'].dtype)
    
    df['Lot Size'] = df['Lot Size'].astype(str).str.replace(' sqft', '', regex=False).str.replace(',', '', regex=False)
    df['Lot Size'] = pd.to_numeric(df['Lot Size'], errors='coerce')

    print("Data type of 'Lot Size' column after cleaning and conversion:")
    print(df['Lot Size'].dtype)
    
    columns_to_check = ['Price', 'Sqr Ft', 'Lot Size', 'Beds', 'Bath', 'Year Built']
    df = df.dropna(subset=columns_to_check)

    print(f"Rows with NaN in {', '.join(columns_to_check)} have been removed.")
    print("New DataFrame shape:", df.shape)
    
    df['Zipcode'] = df['Zipcode'].astype('Int64')
    df['Zipcode'] = df['Zipcode'].astype(str)

    print("Data type of 'Zipcode' column after conversion:")
    print(df['Zipcode'].dtype)
    
    def impute_zipcode_by_group(zipcode_series):
        # Filter out 'nan' string values and ensure they are strings
        valid_zipcodes = zipcode_series[zipcode_series != 'nan'].astype(str)

        if valid_zipcodes.empty:
            return None

        # Extract the first two digits from valid zipcodes
        two_digit_prefixes = valid_zipcodes.str[:2]

        # Calculate the mode (most frequent value) of these two-digit prefixes
        if not two_digit_prefixes.empty:
            mode_prefix = two_digit_prefixes.mode()
            if not mode_prefix.empty:
                return mode_prefix.iloc[0]
        return None

    print("Function 'impute_zipcode_by_group' defined.")
    
    df['Zipcode'] = df.groupby(['State', 'City'])['Zipcode'].transform(lambda x: x.fillna(impute_zipcode_by_group(x) + '000' if impute_zipcode_by_group(x) is not None else x))

    print("Missing 'Zipcode' values imputed based on 'State' and 'City' patterns.")
    
    def impute_zipcode_by_state(zipcode_series):
        # Filter out 'nan' string values and ensure they are strings
        valid_zipcodes = zipcode_series[zipcode_series != 'nan'].astype(str)

        if valid_zipcodes.empty:
            return None

        # Extract the first two digits from valid zipcodes
        two_digit_prefixes = valid_zipcodes.str[:2]

        # Calculate the mode (most frequent value) of these two-digit prefixes
        if not two_digit_prefixes.empty:
            mode_prefix = two_digit_prefixes.mode()
            if not mode_prefix.empty:
                return mode_prefix.iloc[0]
        return None

    print("Function 'impute_zipcode_by_state' defined.")
    
    df['Zipcode'] = df.groupby('State')['Zipcode'].transform(lambda x: x.fillna(impute_zipcode_by_state(x) + '000' if impute_zipcode_by_state(x) is not None else x))

    print("Remaining missing 'Zipcode' values imputed based on 'State' patterns.")
    
    initial_shape = df.shape
    missing_zipcodes_before_drop = df[df['Zipcode'] == 'nan'].shape[0]

    if missing_zipcodes_before_drop > 0:
        df = df[df['Zipcode'] != 'nan']
        print(f"Dropped {missing_zipcodes_before_drop} rows with still missing 'Zipcode' values (represented as 'nan' strings).")
    else:
        print("No 'nan' string values found in 'Zipcode' column after imputation. No rows dropped.")

    print(f"New DataFrame shape: {df.shape}")
    
    df['Zipcode'] = pd.to_numeric(df['Zipcode'], errors='coerce')

    print("Data type of 'Zipcode' column after conversion:")
    print(df['Zipcode'].dtype)

    missing_zipcodes_count = df['Zipcode'].isnull().sum()

    if missing_zipcodes_count > 0:
        mode_zipcode = df['Zipcode'].mode()[0] # Get the first mode if there are multiple
        df['Zipcode'] = df['Zipcode'].fillna(mode_zipcode)
        print(f"Imputed {missing_zipcodes_count} missing 'Zipcode' values with the mode: {mode_zipcode}")
    else:
        print("No missing 'Zipcode' values found after numeric conversion.")

    print("Missing values per column after 'Zipcode' imputation:")
    print(df.isnull().sum())
    
    df['Age'] = 2025 - df['Year Built']

    print("Created 'Age' column based on 'Year Built' and current year (2025).")
    print(df[['Year Built', 'Age']].head())
    
    df = df.drop(columns=['Year Built'])

    print("Removed 'Year Built' column.")
    print("DataFrame information after dropping 'Year Built' column:")
    df.info()
    
    df_plot = df.copy()
    df_plot['Sqr Ft'] = df_plot['Sqr Ft'].fillna(1).replace(0, 1) # Replace 0 with 1 to avoid division by zero if scaling

    plt.figure(figsize=(10, 7))
    df_plot.plot(kind="scatter", x="Longitude", y="Latitude", grid=True,
                s=df_plot["Sqr Ft"] / 10, label="Square Feet", # Scaling 'Sqr Ft' for point size
                c="Price", cmap="jet", colorbar=True,
                legend=True, sharex=False, ax=plt.gca()) # ax=plt.gca() ensures it plots on the current figure

    plt.title("Property Prices by Location (Size: Square Feet, Color: Price)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.show()
    
    return df



def load_data(filename = "processed_data.csv"): 
    base_dir = os.path.dirname(os.path.abspath(__file__))  #current file directory
    file_path = os.path.join(base_dir, "../datas", filename)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {filename} does not exist in the datas directory.")
    
    data = pd.read_csv(file_path)
    print(f"Data loaded successfully from {file_path}") 
    print(f"Data shape: {data.shape[0]} rows and {data.shape[1]} columns") 
    return data

