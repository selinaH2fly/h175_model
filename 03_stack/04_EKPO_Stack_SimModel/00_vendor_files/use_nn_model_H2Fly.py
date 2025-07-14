from model_wrapper import ModelPredictor
import pandas as pd
import os

# === Beispiel: train_and_save_model ausführen ===
if __name__ == '__main__':
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Debug: Print the paths and check if files exist
    model_path = os.path.join(script_dir, 'NMi_mlp_model.pkl')
    scaler_X_path = os.path.join(script_dir, 'NMi_scaler_X.pkl')
    scaler_y_path = os.path.join(script_dir, 'NMi_scaler_y.pkl')
    
    print(f"Script directory: {script_dir}")
    print(f"Model path: {model_path}")
    print(f"Model file exists: {os.path.exists(model_path)}")
    print(f"Scaler X file exists: {os.path.exists(scaler_X_path)}")
    print(f"Scaler y file exists: {os.path.exists(scaler_y_path)}")
    
    #path = r"C:\Users\TIL1590\OneDrive - ElringKlinger AG\Desktop\NN_2025\data_20250508.xlsx"
    #df = pd.read_excel(path)
    input_cols = ["j", "T_Co_in", "T_Co_out", "T_DP_An_in", "c_H2_out", "lambda_ca", "RH_Ca_in", "p_ca", "stack"]#["Ca_in_p_OUT","Ca_in_RH_IN", "Lambda_Luft","An_in_p_OUT","An_in_RH_IN","An_in_X_H2_IN","Lambda_H2","Cool_in_T_IN","Cool_dT_OUT", "ElPort_I_IN"] #df.columns[4:13].tolist()
    output_cols = ["EIPort_U_OUT","Ca_dp_LOG","An_dp_LOG","Cool_dp_LOG"]#df.columns[:4].tolist()
    
    # === Nutzung der ModelPredictor-Klasse ===
    stack = ModelPredictor(
        model_path=model_path,
        scaler_X_path=scaler_X_path,
        scaler_y_path=scaler_y_path
    )
    
    
    # === definine operating conditions ===
    
    new_df = pd.DataFrame([
        #columns: 
        # j , T_Co_in, T_Co_out, T_DP_An_in, c_H2_out, lambda_ca, RH_Ca_in, p_ca, stack=1
        [0.13,  61,     62,     55,   50,   2.3,    66, 1.09, 1],
        [1.2,   67,     75,     55,   69,   1.55,   86, 1.46, 1],
        [2.28,  70,     82,     55,   70,   1.55,   56, 2.5,  1],
        [2.61,  71,     85,     55,   70,   1.55,   8,  2.8,  1]
    ], columns=input_cols)
    
    
    # run model to predict stack voltage
    preds = stack.predict(new_df)
    print('Vorhersagen:', preds)