# Iris Flower Classification Project

A complete, production-ready machine learning project to classify Iris flowers based on their sepal and petal dimensions. This project uses the classic Iris dataset and features a beautiful, modern Streamlit web interface.

## Project Structure

- `app.py`: The interactive Streamlit web application.
- `train.py`: The machine learning training script that processes the data and exports the trained model.
- `model.pkl`: The serialized (pickled) Random Forest model used for making predictions in the web app.
- `data/iris.data`: The classic Iris dataset.
- `requirements.txt`: Python package dependencies.
- `notebooks/`: Contains exploratory Jupyter notebooks.

## Installation

1. Make sure you have Python installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Training the Model (Optional)

The repository already includes a trained `model.pkl`. However, if you want to retrain the model, run the training script:

```bash
python train.py
```
This will load `data/iris.data`, train a Random Forest classifier, and generate a new `model.pkl` file.

### 2. Running the Web Application

Launch the Streamlit interface using the following command:

```bash
streamlit run app.py
```

This will automatically open the application in your default web browser, allowing you to use sliders to adjust the flower dimensions and get real-time species predictions.
