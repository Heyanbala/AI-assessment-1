import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
import os
from helper import load_data, analyze_data, save_outputs, save_graphs

def main():
   
    data = load_data("houseprice.csv")  # Load the data
    
    analyze_data(data) # Analyze the data
    
    data.hist(figsize=(12, 10), bins = 50) 
    plt.suptitle("All attributes distribution", fontsize=16)
    save_graphs("all_attributes_distribution")
    plt.show() # Show the histogram plot
    
    save_outputs(data, "processed_data.csv")  # Save the processed data

if __name__ == "__main__":
    main()