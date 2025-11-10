import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
import os
from helper import load_data, analyze_data, save_outputs, save_graphs

def main():
    # Load the data
    data = load_data("houseprice.csv")
    
    # Analyze the data
    analyze_data(data)
    
    
    
    data.hist(figsize=(12, 10), bins = 50)
    plt.suptitle("All attributes distribution", fontsize=16)
    save_graphs("all_attributes_distribution")
    plt.show()
    
    # Save the processed data
    save_outputs(data, "processed_data.csv")
if __name__ == "__main__":
    main()