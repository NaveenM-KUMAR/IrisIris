import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier

def train_model():
    print("Loading data...")
    # Load the Iris dataset
    # The dataset doesn't have a header, so we provide column names
    column_names = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
    data_path = os.path.join(os.path.dirname(__file__), "data", "iris.data")
    
    df = pd.read_csv(data_path, names=column_names)
    
    print("Preparing data...")
    X = df.drop("class", axis=1)
    y = df["class"]
    
    print("Training model...")
    # Using RandomForestClassifier as in the original notebook
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    print("Exporting model to model.pkl...")
    # Save the trained model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
        
    print("Model training complete! model.pkl is ready.")

if __name__ == "__main__":
    train_model()
