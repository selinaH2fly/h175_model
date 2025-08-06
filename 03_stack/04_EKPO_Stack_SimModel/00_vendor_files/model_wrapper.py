import pandas as pd
import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.neural_network import MLPRegressor
# from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib

class ModelPredictor:
    """
    Klasse zum Laden eines gespeicherten Modells und Skalierern.
    Das Modell wird beim Erzeugen der Instanz nur einmal geladen.
    """
    def __init__(
        self,
        model_path: str = 'mlp_model.pkl',
        scaler_X_path: str = 'scaler_X.pkl',
        scaler_y_path: str = 'scaler_y.pkl'
    ):
        self.model = joblib.load(model_path)
        self.scaler_X = joblib.load(scaler_X_path)
        self.scaler_y = joblib.load(scaler_y_path)

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """
        Nimmt ein DataFrame mit Eingabe-Features, skaliert es, macht Vorhersage und gibt die
        zurückskalierten Werte als NumPy-Array zurück.
        
        - testing around with model whether to create stack dependency or not 
        - due to the regression character of the model -- stay within reasonable operating conditions
        _______________________________________________________________________
        input: pd.Dataframe w/
        columns:
        1: j / A/cm2
        2: T_Co_in / °C
        3: T_Co_out: / °C
        4: T_DP_An_in / °C
        5: c_H2_out / %
        6: lambda_ca / 1
        7: RH_Ca_in / %
        8: p_ca / barA
        9: stack --> type in 1 = stack with most points
        
        output: np.array
        U_cell / V
        """
        X = input_df.values
        X_scaled = self.scaler_X.transform(X)
        y_pred_scaled = self.model.predict(X_scaled)
        if y_pred_scaled.ndim == 1:
            y_pred_scaled = y_pred_scaled.reshape(-1, 1) # Einzelne Ausgabespalte
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
        return y_pred