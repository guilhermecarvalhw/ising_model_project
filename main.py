import os
from sklearn.model_selection import train_test_split

import config
import data_loader
import models
import plotting

def main():

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    spin_configs, phase_labels, temperatures, symmetric_magnetization = data_loader.load_and_prepare_data()

    print("\n" + "="*50)
    print("ANALYSE AVEC LES MODÈLES CLASSIQUES")
    print("="*50)
    
    models.run_linear_regression(symmetric_magnetization, temperatures)
    
    y_test_rf, preds_rf, real_class_rf, pred_class_rf, rf_model = models.run_random_forest_regressor(
        symmetric_magnetization, temperatures
    )
    
    plotting.plot_magnetization_vs_temp(temperatures, symmetric_magnetization, rf_model)
    plotting.plot_confusion_matrix(
        real_class_rf, pred_class_rf, "Matrice de Confusion (Forêt Aléatoire)", "rf_confusion_matrix.png"
    )

    print("\n" + "="*50)
    print("ANALYSE AVEC LE RÉSEAU DE NEURONES (CNN)")
    print("="*50)

    X_cnn = data_loader.preprocess_for_cnn(spin_configs)
    
    X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn = train_test_split(
        X_cnn, phase_labels, test_size=config.TEST_SPLIT_RATIO, random_state=config.RANDOM_STATE
    )

    cnn_model = models.build_cnn_model()
    history = models.train_cnn(cnn_model, X_train_cnn, y_train_cnn)

    print("\nÉvaluation du modèle CNN sur les données de test...")
    test_loss, test_mse, test_acc, test_prec, test_rec, test_auc = cnn_model.evaluate(X_test_cnn, y_test_cnn)
    print(f"Précision sur les données de test : {test_acc:.4f}")

    y_pred_proba_cnn = cnn_model.predict(X_test_cnn)
    y_pred_class_cnn = (y_pred_proba_cnn > 0.5).astype(int)
    
    plotting.plot_cnn_history(history)
    plotting.plot_roc_curve(y_test_cnn, y_pred_proba_cnn)
    plotting.plot_confusion_matrix(
        y_test_cnn, y_pred_class_cnn, "Matrice de Confusion (CNN)", "cnn_confusion_matrix.png"
    )

    print("\nAnalyse terminée. Les graphiques sont dans le dossier 'outputs'.")

if __name__ == "__main__":
    main()