import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import time


INPUT_CSV_FILE = 'traffic_density_202412.csv'
OUTPUT_CSV_FILE = 'dec_data_density_feature.csv'
TARGET_VARIABLE = 'TRAFFIC_DENSITY' 
MODEL_FILE_NAME = 'traffic_density_model.joblib'
COLUMNS_FILENAME = 'density_model_columns.joblib'
TEST_DATASET_RATIO = 0.25


# DATA LOADING AND PRE-PROCESSING, CONVERSIONS

def load_and_preprocess_data(file_path):
    print(f"Loading data from file '{file_path}' ")
    df = pd.read_csv(file_path)
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
    numeric_cols = ['MINIMUM_SPEED', 'MAXIMUM_SPEED', 'AVERAGE_SPEED', 'NUMBER_OF_VEHICLES', 'LATITUDE', 'LONGITUDE']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    print("Data loaded and basic preprocessing completed.")
    return df


# FEATURES

def create_features(df, target_col_name):
    print("Featuring started.")
    data = df.copy()
    
    # TİME FEATURES

    data['hour'] = data['DATE_TIME'].dt.hour
    data['day_of_week'] = data['DATE_TIME'].dt.dayofweek
    data['is_weekend'] = (data['DATE_TIME'].dt.dayofweek >= 5).astype(int)

    # SORT DATA
    data = data.sort_values(by=['GEOHASH', 'DATE_TIME'])
    grouped = data.groupby('GEOHASH')

    # LAG AND ROLLİNG FEATURES FOR TARGET VARİABLE
    lags = [1, 2, 24, 168]
    for lag in lags:
        data[f'lag_{lag}_hour_{target_col_name}'] = grouped[target_col_name].transform(lambda x: x.shift(lag))
        
    rolling_windows = [3, 6, 24]
    for window in rolling_windows:
        data[f'rolling_{window}hr_{target_col_name}'] = grouped[target_col_name].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )
    
    # keeping the previous speed and number of vehicles as clues.
    data['lag_1_hour_avg_speed'] = grouped['AVERAGE_SPEED'].transform(lambda x: x.shift(1))
    data['lag_1_hour_vehicles'] = grouped['NUMBER_OF_VEHICLES'].transform(lambda x: x.shift(1))

    print("Feature engineering completed")
    return data


#main part

def main():
    start_time = time.time()
    print("*"*5)
    print("TRAFFIC CONGESTION MODEL TRAINING PROCESS")
    print("*"*5)

    df_raw = load_and_preprocess_data(INPUT_CSV_FILE)
    if df_raw is None: return

    # CREATE A NEW TARGET VARIABLE
    # Sıfıra bölme hatasını önlemek için hıza 1 ekledim
    df_raw[TARGET_VARIABLE] = df_raw['NUMBER_OF_VEHICLES'] / (df_raw['AVERAGE_SPEED'] + 1)
    print(f"\n The new target variable named '{TARGET_VARIABLE}' created ")

    # create features
    df_featured = create_features(df_raw, TARGET_VARIABLE)

    # Preparing the data for the model
    features_to_use = [col for col in df_featured.columns if col not in ['DATE_TIME', TARGET_VARIABLE, 'AVERAGE_SPEED', 'NUMBER_OF_VEHICLES', 'MINIMUM_SPEED', 'MAXIMUM_SPEED']]
    
    df_model_ready = df_featured.dropna(subset=features_to_use + [TARGET_VARIABLE]).copy()
    print(f"Empty rows have been cleared. Number of rows to be used for the model: {len(df_model_ready)}")

    df_model_ready.to_csv(OUTPUT_CSV_FILE, index=False, date_format='%Y-%m-%d %H:%M:%S')
    print(f"updated data set saved as '{OUTPUT_CSV_FILE}' ")

    X = pd.get_dummies(df_model_ready[features_to_use], columns=['GEOHASH'], drop_first=True)
    y = df_model_ready[TARGET_VARIABLE]

    split_index = int(len(X) * (1 - TEST_DATASET_RATIO))
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print(f"\nTraining set size: {len(X_train)} row")
    print(f"test set size: {len(X_test)} row")

    print("\nTraining Random Forest model for density estimation")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, min_samples_leaf=5)
    model.fit(X_train, y_train)
    print("Model trained succesfully")

    print("\nThe model is being evaluated on the test set")
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print("\nTRAFFIC CONGESTION PREDICTION PERFORMANCE")
    print(f"Mean Absolute Error (MAE): {mae:.4f} (density score)")
    print(f"Root Mean Square Error (RMSE): {rmse:.4f} (density score)")
    print(f" (R²) Score: {r2:.4f}")

    print("\nTrained model and columns are being saved")
    joblib.dump(model, MODEL_FILE_NAME)
    joblib.dump(X_train.columns, COLUMNS_FILENAME)
    print(f"  Model saved as '{MODEL_FILE_NAME}' ")
    print(f"  columns saved as '{COLUMNS_FILENAME}' ")
    
    end_time = time.time()
    print(f"\nSüreç {time.strftime('%H:%M:%S', time.gmtime(end_time - start_time))} içinde tamamlandı.")
   

if __name__ == "__main__":
    main()

    