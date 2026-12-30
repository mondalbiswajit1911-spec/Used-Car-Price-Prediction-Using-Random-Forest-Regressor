# Used Car Price Prediction Using Random Forest Regressor

## Overview
This project builds an end-to-end predictive machine learning model using the **Random Forest Regressor** to estimate the fair market listing price (`selling_price`) of pre-owned vehicles in India.

## Dataset
The dataset used is `cardekho_imputated.csv`, which contains 15,412 records of used cars with features such as:
- `car_name`, `brand`, `model`
- `vehicle_age`, `km_driven`
- `seller_type`, `fuel_type`, `transmission_type`
- `mileage`, `engine`, `max_power`, `seats`
- Target: `selling_price`

## Project Structure
The entire project is contained within a single Jupyter Notebook file:
- `Used_Car_Price_Prediction.ipynb`: Contains all data loading, EDA, preprocessing, model training, tuning, evaluation, and artifact saving steps.

## Workflow
1. **Data Loading & Cleaning**: Reading the CSV, dropping redundant columns, and handling duplicates.
2. **Exploratory Data Analysis (EDA)**: Visualizing target distributions, correlations, and outliers .
3. **Feature Engineering**: Splitting features into numerical and categorical, followed by train/test split.
4. **Preprocessing Pipeline**: Applying `StandardScaler` to numerical features and `OneHotEncoder` to categorical features using `ColumnTransformer`.
5. **Model Training**: Training a baseline `RandomForestRegressor`.
6. **Hyperparameter Tuning**: Using `GridSearchCV` to find optimal hyperparameters.
7. **Evaluation**: Assessing performance with MAE, RMSE, and R2 score, along with an Actual vs. Predicted scatter plot.
8. **Feature Importance**: Extracting and visualizing the top 20 most important features.
9. **Cross-Validation**: Running 5-fold cross-validation to ensure model robustness.
10. **Model Persistence**: Saving the final model pipeline using `joblib`.

## Requirements
- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib

## Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/imrup9/Used-Car-Price-Prediction-Using-Random-Forest-Regressor.git
   ```
2. Open `Used_Car_Price_Prediction.ipynb` in Jupyter Notebook or JupyterLab.
3. Ensure `cardekho_imputated.csv` is in the same directory.
4. Run all cells sequentially.

## Results
The model achieves high accuracy in predicting used car prices by leveraging ensemble learning techniques. Detailed metrics and visualizations are available inside the notebook.