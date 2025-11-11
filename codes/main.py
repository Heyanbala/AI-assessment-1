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
    
    houseprice_clean.hist(figsize=(12, 10), bins = 50) 
    plt.suptitle("All attributes distribution", fontsize=16)
    save_graphs("all_attributes_distribution")
    plt.show() # Show the histogram plot

if __name__ == "__main__":
    main()