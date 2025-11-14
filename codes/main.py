import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
import os
from helper import load_data, analyze_data, save_outputs, save_graphs, copy_data

def main():
   
    data = load_data("houseprice.csv")  # Load the data
    
    analyze_data(data) # Analyze the data
    
    #load the copy dataset
    houseprice_clean = copy_data(data)
    save_outputs(houseprice_clean, "processed_data.csv")  # Save the cleaned data
    
    data_pro = load_data("processed_data.csv")  # Load the processed data
    analyze_data(data_pro) # Analyze the processed data
    
    houseprice_clean.hist(figsize=(12, 10), bins = 50) 
    plt.suptitle("All attributes distribution", fontsize=16)
    save_graphs("all_attributes_distribution")
    plt.show() # Show the histogram plot

    df_plot = data_pro.copy()
    #df_plot['Sqr Ft'] = df_plot['Sqr Ft'].fillna(1).replace(0, 1) # Replace 0 with 1 to avoid division by zero if scaling

    #price_vmin = df_plot['Price'].quantile(0.05)
    #price_vmax = df_plot['Price'].quantile(0.95)
    
    plt.figure(figsize=(10, 7))
    df_plot.plot(kind="scatter", x="Longitude", y="Latitude", grid=True, alpha=0.4)
                #s=df_plot["Sqr Ft"] / 10, label="Square Feet", # Scaling 'Sqr Ft' for point size
                #c="Price", cmap="jet", colorbar=True,
                #vmin = price_vmin, vmax = price_vmax,
                #legend=True, sharex=False, ax=plt.gca()) # ax=plt.gca() ensures it plots on the current figure

    #plt.title("Property Prices by Location (Size: Square Feet, Color: Price)")
    #plt.xlabel("Longitude")
    #plt.ylabel("Latitude")
    plt.show()

if __name__ == "__main__":
    main()