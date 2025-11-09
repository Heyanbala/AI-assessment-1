import matplotlib.pyplot as plt  
import pandas as pd
import seaborn as sns
import os
from helper import load_data, analyze_data, save_outputs

def main():
    # Load the data
    data = load_data("houseprice.csv")
    
    # Analyze the data
    analyze_data(data)
    
    def save_grsphs(fig_id, tight_layout=True, fig_extension="png", resolution=300):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../graphs", fig_id + "." + fig_extension)
        if tight_layout:
            plt.tight_layout()
        plt.savefig(path, format=fig_extension, dpi=resolution)
    
    data.hist(figsize=(12, 10), bins = 50)
    plt.suptitle("All attributes distribution", fontsize=16)
    plt.show()
    
    # Save the processed data
    save_outputs(data, "processed_data.csv")
if __name__ == "__main__":
    main()