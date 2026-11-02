"""
Prepare Mouse Data for jPCA Analysis

This script extracts and organizes mouse neural, muscle, and kinematics data
into the format needed for jPCA analysis, similar to jPCA_data_collection.ipynb

Output format: timesteps x neurons, timesteps x muscles, timesteps x kinematics
"""

import json
import numpy as np
import pandas as pd
import os
from pathlib import Path
from collections import defaultdict
import scipy.io


def load_neural_data(json_path):
    """
    Load neural firing rate data from JSON file.
    
    Returns:
        reach_data: Dictionary {reach_id: {cell_idx: {'values': array, 'times': array}}}
        num_cells: Number of neurons
    """
    print(f"Loading neural data from {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    reach_data = defaultdict(lambda: defaultdict(dict))
    cells = data['data']['cell']
    num_cells = len(cells)
    
    for cell_idx, cell in enumerate(cells):
        for fr_record in cell['fr']:
            reach_id = fr_record['reach_id']
            values = np.array(fr_record['values']).flatten()
            times = np.array(fr_record['time']).flatten()
            
            reach_data[reach_id][cell_idx] = {
                'values': values,
                'times': times
            }
    
    print(f"Found {num_cells} neurons across {len(reach_data)} reach trials")
    return reach_data, num_cells


def load_kinematics_data(kinematics_dir, reach_id):
    """
    Load kinematics data for a specific reach trial.
    
    Args:
        kinematics_dir: Directory containing kinematics files
        reach_id: Reach trial ID
    
    Returns:
        real_kinematics: DataFrame with time, paw_x, paw_y, paw_z
        muscle_kinematics: DataFrame with muscle/marker data (if available)
    """
    real_kin_file = os.path.join(kinematics_dir, f'real_kinematics_{reach_id}.csv')
    
    real_kin = None
    if os.path.exists(real_kin_file):
        real_kin = pd.read_csv(real_kin_file)
    
    # Try to load muscle kinematics (OpenSim format)
    muscle_kin_file = os.path.join(kinematics_dir, f'muscle_kinematics_{reach_id}.csv')
    muscle_kin = None
    if os.path.exists(muscle_kin_file):
        # OpenSim format - skip header lines
        try:
            muscle_kin = pd.read_csv(muscle_kin_file, sep='\t', skiprows=4)
        except:
            pass
    
    return real_kin, muscle_kin


def align_data_to_common_timegrid(reach_data, num_cells, kinematics_dir, dt=0.01):
    """
    Align neural and kinematics data to a common time grid for each reach trial.
    
    Args:
        reach_data: Neural data organized by reach_id
        num_cells: Number of neurons
        kinematics_dir: Directory with kinematics CSV files
        dt: Time step (seconds) for common grid
    
    Returns:
        aligned_data: Dictionary {reach_id: {'neural': (T x N), 'kinematics': (T x K), 
                                             'muscle': (T x M), 'times': array}}
    """
    aligned_data = {}
    
    for reach_id in sorted(reach_data.keys()):
        cell_data = reach_data[reach_id]
        
        # Find time range for this reach
        all_times = []
        for cell_idx, data in cell_data.items():
            all_times.extend(data['times'].tolist())
        
        if len(all_times) == 0:
            continue
        
        min_time = min(all_times)
        max_time = max(all_times)
        
        # Create common time grid
        time_bins = np.arange(min_time, max_time + dt, dt)
        T = len(time_bins)
        
        if T < 10:  # Skip very short trials
            continue
        
        # Initialize matrices
        neural_matrix = np.zeros((T, num_cells))
        kinematics_matrix = None
        muscle_matrix = None
        
        # Fill neural data
        for cell_idx in range(num_cells):
            if cell_idx in cell_data:
                values = cell_data[cell_idx]['values']
                times = cell_data[cell_idx]['times']
                
                if len(values) > 0 and len(times) > 0:
                    neural_matrix[:, cell_idx] = np.interp(
                        time_bins, times, values,
                        left=values[0] if len(values) > 0 else 0,
                        right=values[-1] if len(values) > 0 else 0
                    )
        
        # Load and align kinematics data
        real_kin, muscle_kin = load_kinematics_data(kinematics_dir, reach_id)
        
        if real_kin is not None and 'time' in real_kin.columns:
            # Extract kinematics features (paw position, velocity, etc.)
            kin_features = []
            if 'paw_x' in real_kin.columns:
                kin_features.append(real_kin['paw_x'].values)
            if 'paw_y' in real_kin.columns:
                kin_features.append(real_kin['paw_y'].values)
            if 'paw_z' in real_kin.columns:
                kin_features.append(real_kin['paw_z'].values)
            
            if len(kin_features) > 0:
                kin_times = real_kin['time'].values
                K = len(kin_features)
                kinematics_matrix = np.zeros((T, K))
                
                for k_idx, kin_feat in enumerate(kin_features):
                    kinematics_matrix[:, k_idx] = np.interp(
                        time_bins, kin_times, kin_feat,
                        left=kin_feat[0] if len(kin_feat) > 0 else 0,
                        right=kin_feat[-1] if len(kin_feat) > 0 else 0
                    )
        
        # Load muscle data if available
        if muscle_kin is not None and 'time' in muscle_kin.columns:
            # Extract all numeric columns (marker positions, muscle activations, etc.)
            numeric_cols = muscle_kin.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:  # More than just time
                muscle_features = []
                muscle_times = muscle_kin['time'].values
                
                for col in numeric_cols:
                    if col != 'time':
                        # Handle multi-dimensional columns (e.g., Vec3)
                        col_data = muscle_kin[col].values
                        if isinstance(col_data[0], str):
                            # Parse Vec3 format "x,y,z"
                            parsed = [np.array([float(v) for v in val.split(',')]) 
                                     for val in col_data]
                            for dim in range(len(parsed[0])):
                                muscle_features.append([p[dim] for p in parsed])
                        else:
                            muscle_features.append(col_data)
                
                if len(muscle_features) > 0:
                    M = len(muscle_features)
                    muscle_matrix = np.zeros((T, M))
                    
                    for m_idx, muscle_feat in enumerate(muscle_features):
                        muscle_matrix[:, m_idx] = np.interp(
                            time_bins, muscle_times, muscle_feat,
                            left=muscle_feat[0] if len(muscle_feat) > 0 else 0,
                            right=muscle_feat[-1] if len(muscle_feat) > 0 else 0
                        )
        
        aligned_data[reach_id] = {
            'neural': neural_matrix,
            'kinematics': kinematics_matrix,
            'muscle': muscle_matrix,
            'times': time_bins
        }
    
    print(f"Aligned data for {len(aligned_data)} reach trials")
    return aligned_data


def prepare_jpca_matrices(aligned_data, normalize=True):
    """
    Prepare data matrices in format for jPCA analysis.
    
    Returns:
        neural_data: Dictionary {condition_idx: (T x N) array}
        kinematics_data: Dictionary {condition_idx: (T x K) array}
        muscle_data: Dictionary {condition_idx: (T x M) array}
        times: Time array (same for all conditions)
    """
    neural_data = {}
    kinematics_data = {}
    muscle_data = {}
    times = None
    
    sorted_reaches = sorted(aligned_data.keys())
    
    for cond_idx, reach_id in enumerate(sorted_reaches):
        data = aligned_data[reach_id]
        
        # Neural data
        neural_matrix = data['neural'].copy()
        # Remove neurons with zero variance
        neuron_vars = np.var(neural_matrix, axis=0)
        valid_neurons = neuron_vars > 1e-10
        neural_matrix = neural_matrix[:, valid_neurons]
        
        if neural_matrix.shape[1] > 0:
            if normalize:
                mean = np.mean(neural_matrix, axis=0, keepdims=True)
                std = np.std(neural_matrix, axis=0, keepdims=True) + 1e-10
                neural_matrix = (neural_matrix - mean) / std
            neural_data[cond_idx] = neural_matrix
        
        # Kinematics data
        if data['kinematics'] is not None:
            kin_matrix = data['kinematics'].copy()
            if normalize:
                mean = np.mean(kin_matrix, axis=0, keepdims=True)
                std = np.std(kin_matrix, axis=0, keepdims=True) + 1e-10
                kin_matrix = (kin_matrix - mean) / std
            kinematics_data[cond_idx] = kin_matrix
        
        # Muscle data
        if data['muscle'] is not None:
            muscle_matrix = data['muscle'].copy()
            if normalize:
                mean = np.mean(muscle_matrix, axis=0, keepdims=True)
                std = np.std(muscle_matrix, axis=0, keepdims=True) + 1e-10
                muscle_matrix = (muscle_matrix - mean) / std
            muscle_data[cond_idx] = muscle_matrix
        
        # Store times (should be same for all, but use first)
        if times is None:
            times = data['times']
    
    print(f"\nPrepared data:")
    print(f"  Neural: {len(neural_data)} conditions")
    if neural_data:
        print(f"    Shape: {list(neural_data.values())[0].shape}")
    print(f"  Kinematics: {len(kinematics_data)} conditions")
    if kinematics_data:
        print(f"    Shape: {list(kinematics_data.values())[0].shape}")
    print(f"  Muscle: {len(muscle_data)} conditions")
    if muscle_data:
        print(f"    Shape: {list(muscle_data.values())[0].shape}")
    
    return neural_data, kinematics_data, muscle_data, times


def save_for_jpca(neural_data, kinematics_data, muscle_data, times, output_dir):
    """
    Save data in .mat format compatible with jPCA analysis.
    
    Format matches jPCA_data_collection.ipynb:
    Data['A'][condition_idx] = (T x N) array
    Data['times'] = time array
    """
    os.makedirs(output_dir, exist_ok=True)
    
    num_conditions = max(
        len(neural_data) if neural_data else 0,
        len(kinematics_data) if kinematics_data else 0,
        len(muscle_data) if muscle_data else 0
    )
    
    # Prepare times array (reshape to column vector)
    times_array = times.reshape(-1, 1)
    
    # Save neural data
    if neural_data:
        neural_struct = np.empty((num_conditions,), dtype=[('A', 'O'), ('times', 'O')])
        for cond_idx in range(num_conditions):
            if cond_idx in neural_data:
                neural_struct['A'][cond_idx] = neural_data[cond_idx]
            else:
                neural_struct['A'][cond_idx] = np.array([])
            neural_struct['times'][cond_idx] = times_array
        
        scipy.io.savemat(
            os.path.join(output_dir, 'mouse_neural_data.mat'),
            {'Data': neural_struct}
        )
        print(f"\nSaved neural data: {len(neural_data)} conditions")
    
    # Save kinematics data
    if kinematics_data:
        kin_struct = np.empty((num_conditions,), dtype=[('A', 'O'), ('times', 'O')])
        for cond_idx in range(num_conditions):
            if cond_idx in kinematics_data:
                kin_struct['A'][cond_idx] = kinematics_data[cond_idx]
            else:
                kin_struct['A'][cond_idx] = np.array([])
            kin_struct['times'][cond_idx] = times_array
        
        scipy.io.savemat(
            os.path.join(output_dir, 'mouse_kinematics_data.mat'),
            {'Data': kin_struct}
        )
        print(f"Saved kinematics data: {len(kinematics_data)} conditions")
    
    # Save muscle data
    if muscle_data:
        muscle_struct = np.empty((num_conditions,), dtype=[('A', 'O'), ('times', 'O')])
        for cond_idx in range(num_conditions):
            if cond_idx in muscle_data:
                muscle_struct['A'][cond_idx] = muscle_data[cond_idx]
            else:
                muscle_struct['A'][cond_idx] = np.array([])
            muscle_struct['times'][cond_idx] = times_array
        
        scipy.io.savemat(
            os.path.join(output_dir, 'mouse_muscle_data.mat'),
            {'Data': muscle_struct}
        )
        print(f"Saved muscle data: {len(muscle_data)} conditions")


def main():
    """Main function to prepare mouse data for jPCA."""
    
    # Configuration
    json_path = "scripts/mouse_data/Dylan_210511_fChR5_NPresults_short.json"
    kinematics_dir = "scripts/mouse_data/kinematics_Dylan_210511_fChR5_NPresults_short"
    output_dir = "scripts/jpca_mouse_data"
    
    print("=" * 60)
    print("Preparing Mouse Data for jPCA Analysis")
    print("=" * 60)
    
    # Load neural data
    reach_data, num_cells = load_neural_data(json_path)
    
    # Align all data to common time grid
    aligned_data = align_data_to_common_timegrid(
        reach_data, num_cells, kinematics_dir, dt=0.01
    )
    
    # Prepare matrices for jPCA
    neural_data, kinematics_data, muscle_data, times = prepare_jpca_matrices(
        aligned_data, normalize=True
    )
    
    # Save in .mat format
    save_for_jpca(neural_data, kinematics_data, muscle_data, times, output_dir)
    
    print("\n" + "=" * 60)
    print("Data preparation complete!")
    print(f"Output saved to: {output_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()

