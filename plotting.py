import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.metrics import mean_squared_error

import config

def plot_magnetization_vs_temp(temperatures, symmetric_magnetization, rf_model):
    """
    Crée le graphique en violon de la magnétisation en fonction de la température.
    """
    print("Création du graphique en violon...")
    kde_data = pd.DataFrame({'T': temperatures, 'Sym': symmetric_magnetization.flatten()})
    nom_temp = np.arange(0.25, 4.25, 0.25)
    
    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.get_cmap('winter', 16)

    for i in range(16):
        violinplot = ax.violinplot(
            kde_data[kde_data['T'] == nom_temp[i]]['Sym'],
            positions=[nom_temp[i]],
            showmeans=False, showextrema=True, widths=1.05, vert=False,
        )
        for pc in violinplot['bodies']:
            pc.set_facecolor(cmap(i))
        for part in ['cmaxes', 'cmins', 'cbars']:
            violinplot[part].set_color(cmap(i))
            violinplot[part].set_alpha(0.4)

    x_new = np.linspace(0, 1, 100)
    y_new = rf_model.predict(x_new.reshape(-1, 1))
    mse = mean_squared_error(kde_data['T'], rf_model.predict(kde_data['Sym'].values.reshape(-1, 1)))
    
    ax.plot(x_new, y_new, color='r', linewidth=2, zorder=0, label="Forêt Aléatoire")
    ax.legend()
    ax.set_yticks(nom_temp, minor=True)
    ax.set_xlabel("Densité symétrisée")
    ax.set_ylabel("Température")
    ax.set_title(f"$T(d)$ : MSE = {mse:.3f}")
    ax.grid(which='major', alpha=0.5, zorder=-1)
    ax.grid(which='minor', alpha=0.2, linestyle='--', zorder=-1)
    
    plt.tight_layout()
    fig.savefig(config.OUTPUT_DIR + "rf_regression_results.png", dpi=300)
    plt.show()

def plot_confusion_matrix(y_true, y_pred, title, filename):
    """
    Affiche et sauvegarde une matrice de confusion.
    """
    conf_mat = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=['Ordonnée', 'Désordonnée'])
    disp.plot(cmap='Blues')
    plt.title(title)
    plt.savefig(config.OUTPUT_DIR + filename, dpi=300)
    plt.show()

def plot_cnn_history(history):
    """
    Affiche et sauvegarde l'historique d'entraînement du CNN.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))
    
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.set_title('Évolution de la Perte (Loss)')

    ax2.plot(history.history['accuracy'], label='Training Accuracy')
    ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.set_title('Évolution de la Précision (Accuracy)')
    
    plt.tight_layout()
    fig.savefig(config.OUTPUT_DIR + "cnn_training_history.png", dpi=300)
    plt.show()

def plot_roc_curve(y_true, y_pred_proba):
    """
    Affiche et sauvegarde la courbe ROC.
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('Taux de Faux Positifs')
    plt.ylabel('Taux de Vrais Positifs')
    plt.title('Courbe ROC')
    plt.legend(loc='lower right')
    plt.savefig(config.OUTPUT_DIR + "cnn_roc_curve.png", dpi=300)
    plt.show()