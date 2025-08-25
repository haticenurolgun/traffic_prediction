import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns


INPUT_CSV_FILE = 'traffic_density_202412.csv'
TARGET_VARIABLE = 'AVERAGE_SPEED'

MODEL_FILENAME = 'speed_model.joblib'
COLUMNS_FILENAME = 'speed_model_columns.joblib'
TEST_SET_RATIO = 0.25


# DATA LOADING AND PRE-PROCESSING FUNCTION

def load_and_preprocess_data(file_path):
    print(f" Loading data from '{file_path}' ")
    df = pd.read_csv(file_path)
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
    numeric_cols = ['MINIMUM_SPEED', 'MAXIMUM_SPEED', 'AVERAGE_SPEED', 'NUMBER_OF_VEHICLES', 'LATITUDE', 'LONGITUDE']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    print("Data loaded. Preprocess is done")
    return df


# feature engineering

def create_features(df):
    print("\nfeaturing started")
    data = df.copy()
    
    # Time based features
    data['hour'] = data['DATE_TIME'].dt.hour
    data['day_of_week'] = data['DATE_TIME'].dt.dayofweek
    data['is_weekend'] = (data['DATE_TIME'].dt.dayofweek >= 5).astype(int)

    data = data.sort_values(by=['GEOHASH', 'DATE_TIME'])
    grouped = data.groupby('GEOHASH')

  
    # lag and rooling features for speed
    lags_speed = [1, 2, 24, 168]
    for lag in lags_speed:
        data[f'lag_{lag}_hour_avg_speed'] = grouped['AVERAGE_SPEED'].transform(lambda x: x.shift(lag))
    
    rolling_windows = [3, 6, 24]
    for window in rolling_windows:
        data[f'rolling_{window}hr_avg_speed'] = grouped['AVERAGE_SPEED'].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )

    # lag features for number of vehicle
    lags_volume = [1, 24, 168]
    for lag in lags_volume:
        data[f'lag_{lag}_hour_vehicles'] = grouped['NUMBER_OF_VEHICLES'].transform(lambda x: x.shift(lag))

    print("feature engineering is done.")
    return data


# MAİN 

def main():
    start_time = time.time()
    
    print(" 1: SPEED ESTIMATION MODEL TRAINING PROCESS")
    

    df_raw = load_and_preprocess_data(INPUT_CSV_FILE)
    df_featured = create_features(df_raw)

    # features to use 

    features_to_use = [col for col in df_featured.columns if col not in ['DATE_TIME', TARGET_VARIABLE, 'MINIMUM_SPEED', 'MAXIMUM_SPEED']]
    
    df_model_ready = df_featured.dropna(subset=features_to_use + [TARGET_VARIABLE]).copy()
    print(f"\nEmpty rows have been cleared. Number of rows to be used for the model: {len(df_model_ready)}")
    
    ## !!! target variable = speed
    X = pd.get_dummies(df_model_ready[features_to_use], columns=['GEOHASH'], drop_first=True)
    y = df_model_ready[TARGET_VARIABLE]

    split_index = int(len(X) * (1 - TEST_SET_RATIO))
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print(f"\ntraining set size: {len(X_train)} row")
    print(f"Test set size: {len(X_test)} row")

    print("\nRandom Forest model for speed estimation is training ")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, min_samples_leaf=5)
    model.fit(X_train, y_train)
    print("The model was successfully trained.")

    print("\nThe model is being evaluated on the test set.")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\nSPEED ESTIMATION PERFORMANCE (DECEMBER TEST SET)")
    print(f"Mean Absolute Error (MAE): {mae:.4f} km/s")
    print(f"Root Mean Square Error (RMSE): {rmse:.4f} km/s")
    print(f"R² Score: {r2:.4f}")
    
    joblib.dump(model, MODEL_FILENAME)
    joblib.dump(X_train.columns, COLUMNS_FILENAME)
    print(f" Model saved as '{MODEL_FILENAME}' ")
    print(f" Columns saved as '{COLUMNS_FILENAME}' ")
    
    
    plt.figure(figsize=(15, 7))
    plt.plot(y_test.values[:1000], label='Real speed', color='blue')
    plt.plot(predictions[:1000], label='predicted speed', color='red', linestyle='--')
    plt.title('Speed Prediction Performance (First 1000 Points from Test Set)')
    plt.ylabel('average speed(km/h)')
    plt.legend()
    plt.savefig('speed_model_performance.png')
    
    end_time = time.time()
    print(f"\nSüreç {time.strftime('%H:%M:%S', time.gmtime(end_time - start_time))} içinde tamamlandı.")
    

if __name__ == "__main__":
    main()


