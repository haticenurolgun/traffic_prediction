import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import time
import matplotlib.pyplot as plt
import seaborn as sns


INPUT_CSV_FILE = 'traffic_density_202412.csv'
TARGET_VARIABLE = 'NUMBER_OF_VEHICLES' 

MODEL_FILENAME = 'vehicle_model.joblib'
COLUMNS_FILENAME = 'vehicle_model_columns.joblib'
TEST_SET_RATIO = 0.25


def load_and_preprocess_data(file_path):
    print(f" data loading from '{file_path}' ")
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip() #sütun isimlerinde boşluk varsa temizlemek için
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
    numeric_cols = ['MINIMUM_SPEED', 'MAXIMUM_SPEED', 'AVERAGE_SPEED', 'NUMBER_OF_VEHICLES', 'LATITUDE', 'LONGITUDE']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    print("Veri yüklendi ve temel ön işleme tamamlandı.")
    return df


def create_features(df):
    print("\nfeature engineering started.")
    data = df.copy()
    
    data['hour'] = data['DATE_TIME'].dt.hour
    data['day_of_week'] = data['DATE_TIME'].dt.dayofweek
    data['is_weekend'] = (data['DATE_TIME'].dt.dayofweek >= 5).astype(int)

    data = data.sort_values(by=['GEOHASH', 'DATE_TIME'])
    grouped = data.groupby('GEOHASH')

  
    
    lags_speed = [1, 2, 24, 168]
    for lag in lags_speed:
        data[f'lag_{lag}_hour_avg_speed'] = grouped['AVERAGE_SPEED'].transform(lambda x: x.shift(lag))
    
    rolling_windows = [3, 6, 24]
    for window in rolling_windows:
        data[f'rolling_{window}hr_avg_speed'] = grouped['AVERAGE_SPEED'].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )

    lags_volume = [1, 2, 24, 168] 
    for lag in lags_volume:
        data[f'lag_{lag}_hour_vehicles'] = grouped['NUMBER_OF_VEHICLES'].transform(lambda x: x.shift(lag))

    print("Özellik mühendisliği tamamlandı.")
    return data


def main():
    start_time = time.time()
    print(" "*5)
    print("model training started(number of vehicle)")
    print(" "*5)

    df_raw = load_and_preprocess_data(INPUT_CSV_FILE)
    df_featured = create_features(df_raw)

    features_to_use = [col for col in df_featured.columns if col not in ['DATE_TIME', TARGET_VARIABLE, 'MINIMUM_SPEED', 'MAXIMUM_SPEED']]
    
    df_model_ready = df_featured.dropna(subset=features_to_use + [TARGET_VARIABLE]).copy()
    print(f"\nEmpty rows have been removed. Number of rows to be used for the model: {len(df_model_ready)}")
    
    ## !! target variable is number of vehicle
    X = pd.get_dummies(df_model_ready[features_to_use], columns=['GEOHASH'], drop_first=True)
    y = df_model_ready[TARGET_VARIABLE]

    split_index = int(len(X) * (1 - TEST_SET_RATIO))
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print(f"\ntrain set len: {len(X_train)} ")
    print(f"Test set len: {len(X_test)} ")

    print("\nRandom Forest model training for number of vehicles ")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, min_samples_leaf=5)
    model.fit(X_train, y_train)
    print("Model trained successfully")

    print("\nThe model is being evaluated on a test set.")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\n prediction performans(dec-num of vehicle) ")
    print(f"mean absolute error (MAE) is: {mae:.4f} vehicle ")
    print(f"Root Mean Square Error (RMSE): {rmse:.4f} vehicle")
    print(f" R² Score: {r2:.4f}")

    print("\nNumber of Trained Vehicles Model and columns are being saved.")
    joblib.dump(model, MODEL_FILENAME)
    joblib.dump(X_train.columns, COLUMNS_FILENAME)
    print(f"  Model saved as '{MODEL_FILENAME}' ")
    print(f"  columns saved as '{COLUMNS_FILENAME}' ")
    
    end_time = time.time()
    print(f"\nprocess completed within {time.strftime('%H:%M:%S', time.gmtime(end_time - start_time))} minute")
    print(" "*5)

if __name__ == "__main__":
    main()

