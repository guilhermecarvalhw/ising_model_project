import pickle
import numpy as np
import config

def read_ising_file(filename, is_label=False):
    """Fonction interne pour lire un fichier de données .pkl."""
    filepath = config.DATA_DIR + filename
    data = pickle.load(open(filepath, 'rb'))
    if is_label:
        return data

    return np.unpackbits(data).astype(int).reshape(-1, config.LATTICE_DIM**2)


def load_and_prepare_data():
    """
    Charge les configurations de spins, les labels de phase, et calcule la magnétisation.
    """
    print("Chargement des données...")
    
    spin_configs_flat = read_ising_file("Ising2DFM_reSample_L40_T=All.pkl")
    phase_labels = read_ising_file("Ising2DFM_reSample_L40_T=All_labels.pkl", is_label=True)

    # Remodeler les spins en grilles de 40x40
    spin_configs = spin_configs_flat.reshape(-1, config.LATTICE_DIM, config.LATTICE_DIM)

    # Charger les données de température (tot_label dans votre code)
    temperatures = []
    temp_range = np.arange(0.25, 4.25, 0.25)
    for T in temp_range:
        filename = f'Ising2DFM_reSample_L40_T={T:.2f}.pkl'
        temp_data = read_ising_file(filename)
        temperatures.extend([T] * temp_data.shape[0])
    temperatures = np.array(temperatures)

    # Calculer la magnétisation symétrisée (tot_data_sym)
    # C'est une mesure de l'ordre global du système, de 0 (désordre) à 1 (ordre)
    symmetric_magnetization = 2 * np.abs(spin_configs_flat.mean(axis=1) - 0.5)

    print("Données chargées.")
    return spin_configs, phase_labels, temperatures, symmetric_magnetization.reshape(-1, 1)

def preprocess_for_cnn(spin_data):
    """
    Prétraite les données de spin pour le CNN en appliquant la symétrie de spin-flip.
    """
    # Pour chaque grille, si la majorité des spins est 'down' (0), on inverse tous les spins.
    # Cela aide le CNN en réduisant la variance des données d'entrée.
    mean_val = spin_data.mean(axis=(1, 2))
    spin_data_sym = spin_data.copy().astype(np.uint8)
    spin_data_sym[mean_val < 0.5] = np.invert(spin_data_sym[mean_val < 0.5]) // 255
    
    # Ajoute une dimension de canal pour les couches de convolution
    return spin_data_sym.reshape(spin_data_sym.shape[0], config.LATTICE_DIM, config.LATTICE_DIM, 1)