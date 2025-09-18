import torch
import torch.nn as nn
import numpy as np

input_size = 6
hidden_size = 60
output_size = 1

model = nn.Sequential(nn.Linear(input_size, hidden_size, bias=True),
                    nn.BatchNorm1d(hidden_size),
                    nn.SiLU(),
                    nn.Dropout(),
                    nn.Linear(hidden_size, hidden_size, bias=True),
                    nn.BatchNorm1d(hidden_size),
                    nn.SiLU(),
                    nn.Dropout(),
                    nn.Linear(hidden_size, hidden_size, bias=True),
                    nn.BatchNorm1d(hidden_size),
                    nn.SiLU(),
                    nn.Dropout(),
                    nn.Linear(hidden_size, output_size,bias=True),
                    nn.ReLU()

)

# Load the model's state dictionary from the saved file
model.load_state_dict(torch.load('h3o_both_equal_NN_model_1.5mill_60hidden_0_decay_atom_sorted_revised_standardized.pth',map_location=torch.device('cpu')))

# Put the model in evaluation mode
model.eval()

means = np.load('h3o_mobml_full_training_atom_sort_revised_X_both_means.npy')
stds = np.load('h3o_mobml_full_training_atom_sort_revised_X_both_stds.npy')

def unsorted_CM(molecule_coords, atomic_numbers, full=False, revised=False):
    """
    Calculate the lower triangle of the unsorted Coulomb matrix for a set of structures.
    
    Parameters:
    molecule_coords (np.ndarray): An array of shape (n_molecules, n_atoms, 3) containing the Cartesian coordinates.
    atomic_numbers (np.ndarray): An array of shape (n_atoms,) containing the atomic numbers.
    full (Boolean): True if you want the full Coulomb matrix returned instead of just the lower triangle

    Returns:
    np.ndarray: An array of lower triangles of the unsorted coulomb matrices of shape (n_molecules, (n_atoms x n_atoms-1)/2).
    """

    n_molecules, n_atoms, _ = molecule_coords.shape
    
    # Initialize the Coulomb matrices
    coulomb_matrices = np.zeros((n_molecules, n_atoms, n_atoms))
    
    # Compute pairwise distance matrices
    distance_matrices = np.linalg.norm(molecule_coords[:, :, np.newaxis] - molecule_coords[:, np.newaxis, :], axis=-1)
    
    # Calculate off-diagonal elements
    Z_product = atomic_numbers[:, np.newaxis] * atomic_numbers[np.newaxis, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        if revised == True:
            numerator = 1
        else:
            numerator = Z_product

        coulomb_matrices = numerator / distance_matrices
        coulomb_matrices[distance_matrices == 0] = 0  # Handle division by zero
    
    # Calculate diagonal elements
    if revised == True:
        diagonal_elements = atomic_numbers
    else:
        diagonal_elements = 0.5 * atomic_numbers**2.4
        
    np.einsum('ijj->ij', coulomb_matrices)[:] = diagonal_elements
    
    lower_triangles = np.zeros((n_molecules, n_atoms * (n_atoms - 1) // 2))
    
    for a in range(n_molecules):

        lower_triangles[a] = coulomb_matrices[a][np.tril_indices(n_atoms, -1)]
    
    if full == True:
        return coulomb_matrices
    
    else:
        return lower_triangles

def atom_sorted_CM(molecule_coords,atomic_numbers, full=False, revised=False):
    """
    Calculate the lower triangle of the atom sorted Coulomb matrix for a set of structures.
    
    Parameters:
    molecule_coords (np.ndarray): An array of shape (n_molecules, n_atoms, 3) containing the Cartesian coordinates.
    atomic_numbers (np.ndarray): An array of shape (n_atoms,) containing the atomic numbers.

    Returns:
    np.ndarray: An array of input features for the nn model of shape (n_molecules, (n_atoms x n_atoms-1)/2).
    """
    n_molecules, n_atoms, _ = molecule_coords.shape

    if revised == True:
        coulomb_matrices = unsorted_CM(molecule_coords, atomic_numbers, full=True, revised=True)
    else:
        coulomb_matrices = unsorted_CM(molecule_coords, atomic_numbers, full=True, revised=False)

    lower_triangles = np.zeros((n_molecules, n_atoms * (n_atoms - 1) // 2))
    sorted_CMs = np.zeros((n_molecules, n_atoms, n_atoms))

    for a in range(n_molecules):

        l1_norms = np.linalg.norm(coulomb_matrices[a], ord=1, axis=0)  # Calculate L1 norms of each column
        sorted_indices = np.argsort(l1_norms)[::-1]  # Sort in descending order of L1 norms
        sorted_CMs[a] = coulomb_matrices[a][:, sorted_indices][sorted_indices, :]
        
        lower_tri = np.tril_indices(n_atoms, -1)
            
        lower_triangles[a] = sorted_CMs[a][lower_tri]
    
    if full == True:
        return sorted_CMs
    
    else:
        return lower_triangles

def cart_to_pot(cds):
    """
    Calculates the potential energies of input geometries for H3O- in a.u.
    for use in DMC simulations

    Parameters:
    cds (np.ndarray): An array of shape (n_molecules, 4, 3) containing the Cartesian coordinates in Bohr.

    Returns:
    np.ndarray: An array shape (n_molecules, ) of potenial energies in a.u.
    """
    atoms = np.array([8,1,1,1])
    
    features = atom_sorted_CM(cds,atoms,False,True)

    std_features = (features - means)/stds
      
    energy = model(torch.tensor(std_features,dtype=torch.float32))
    #convert output back to unshifted energy in a.u.
    energy_unshifted = torch.tensor([(10**(i)-100)/219474.63136320 for i in energy])
    
    energy_final = energy_unshifted.detach().numpy().reshape(len(cds))

    """v1 = cds[:,1]-cds[:,3]
    v2 = cds[:,2]-cds[:,3]

    r_h1 = np.linalg.norm(v1,axis=1)
    r_h2 = np.linalg.norm(v2,axis=1)

    h_diff = r_h1 - r_h2

    for i in range(len(h_diff)):
        if h_diff[i] < 0:
            energy_final[i] = 10"""

    return energy_final
