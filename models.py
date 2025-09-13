import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.metrics import Precision, Recall, AUC
from tensorflow.keras.callbacks import EarlyStopping

import config

def run_linear_regression(X_magnetization, y_temperatures):
    """
    Entraîne un modèle de régression linéaire polynomiale pour prédire la température.
    """
    print("\n--- Entraînement du Modèle Linéaire ---")
    # Créer des caractéristiques polynomiales (d, d^2, d^3, d^4)
    X_poly = np.c_[X_magnetization, X_magnetization**2, X_magnetization**3, X_magnetization**4]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_poly, y_temperatures, test_size=config.TEST_SPLIT_RATIO, random_state=config.RANDOM_STATE
    )
    
    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)
    predictions = linear_model.predict(X_test)
    
    mse = mean_squared_error(y_test, predictions)
    print(f"MSE (Régression Linéaire) : {mse:.4f}")


def run_random_forest_regressor(X_magnetization, y_temperatures):
    """
    Entraîne un modèle de Forêt Aléatoire pour prédire la température.
    """
    print("\n--- Entraînement de la Forêt Aléatoire ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X_magnetization, y_temperatures, test_size=config.TEST_SPLIT_RATIO, random_state=config.RANDOM_STATE
    )

    forest_model = RandomForestRegressor(
        max_depth=config.RF_MAX_DEPTH,
        bootstrap=True,
        n_estimators=config.RF_N_ESTIMATORS,
        random_state=config.RANDOM_STATE
    )
    forest_model.fit(X_train, y_train)
    
    predictions = forest_model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"MSE (Forêt Aléatoire) : {mse:.4f}")

    real_class = (y_test > config.CRITICAL_TEMP).astype(int)
    pred_class = (predictions > config.CRITICAL_TEMP).astype(int)
    
    return y_test, predictions, real_class, pred_class, forest_model


def build_cnn_model():
    """
    Construit l'architecture du modèle CNN.
    """
    model = Sequential([
        Conv2D(16, (5, 5), input_shape=(config.LATTICE_DIM, config.LATTICE_DIM, 1), padding='same', activation='relu'),
        MaxPooling2D(2),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid') # classification binaire
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['mse', 'accuracy', Precision(), Recall(), AUC()]
    )
    model.summary()
    return model

def train_cnn(model, X_train, y_train):
    """
    Entraîne le modèle CNN.
    """
    print("\n--- Entraînement du CNN ---")
    callback = EarlyStopping(monitor='val_loss', patience=config.CNN_PATIENCE)
    
    history = model.fit(
        X_train, y_train,
        epochs=config.CNN_EPOCHS,
        batch_size=config.CNN_BATCH_SIZE,
        validation_split=0.2,
        callbacks=[callback]
    )
    return history