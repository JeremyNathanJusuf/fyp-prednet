'''
Quick evaluation script to visualize PredNet predictions on Moving MNIST.
Plots a few sample sequences comparing actual vs predicted frames.
'''

import warnings
warnings.filterwarnings('ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from keras.models import Model, model_from_json
from keras.layers import Input
from prednet import PredNet


# Configuration
MNIST_DATA_PATH = './mnist_test_seq.npy'
WEIGHTS_DIR = './model_data_keras2/'
OUTPUT_DIR = './mnist_results/'

NUM_SAMPLES = 3  # Number of sequences to plot
NT = 10  # Number of timesteps


def preprocess_sequence(X_raw, target_h=128, target_w=160):
    """Preprocess a single sequence: resize and convert to RGB."""
    nt = X_raw.shape[0]
    X_out = np.zeros((nt, 3, target_h, target_w), dtype=np.float32)
    
    for t in range(nt):
        frame = X_raw[t].astype(np.float32) / 255.0
        frame_uint8 = (frame * 255).astype(np.uint8)
        pil_img = Image.fromarray(frame_uint8, mode='L')
        pil_img_resized = pil_img.resize((target_w, target_h), Image.LANCZOS)
        frame_resized = np.array(pil_img_resized).astype(np.float32) / 255.0
        for c in range(3):
            X_out[t, c] = frame_resized
    
    return X_out


def plot_predictions(X_actual, X_pred, save_path, sequence_idx=0):
    """Plot actual vs predicted frames for a single sequence."""
    nt = X_actual.shape[0]
    
    # Convert from (time, channels, h, w) to (time, h, w, channels)
    X_actual_vis = np.transpose(X_actual, (0, 2, 3, 1))
    X_pred_vis = np.transpose(X_pred, (0, 2, 3, 1))
    
    fig, axes = plt.subplots(2, nt, figsize=(nt * 2, 4))
    
    for t in range(nt):
        # Actual frame
        axes[0, t].imshow(X_actual_vis[t])
        axes[0, t].axis('off')
        axes[0, t].set_title(f't={t}', fontsize=8)
        if t == 0:
            axes[0, t].set_ylabel('Actual', fontsize=10)
        
        # Predicted frame
        axes[1, t].imshow(np.clip(X_pred_vis[t], 0, 1))
        axes[1, t].axis('off')
        if t == 0:
            axes[1, t].set_ylabel('Predicted', fontsize=10)
    
    plt.suptitle(f'Sequence {sequence_idx}', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {save_path}')


def main():
    print("=" * 50)
    print("PredNet Quick Evaluation on Moving MNIST")
    print("=" * 50)
    
    # Load model
    weights_file = os.path.join(WEIGHTS_DIR, 'tensorflow_weights/prednet_kitti_weights.hdf5')
    json_file = os.path.join(WEIGHTS_DIR, 'prednet_kitti_model.json')
    
    print("\nLoading model...")
    with open(json_file, 'r') as f:
        json_string = f.read()
    
    train_model = model_from_json(json_string, custom_objects={'PredNet': PredNet})
    train_model.load_weights(weights_file)
    
    # Create prediction model
    layer_config = train_model.layers[1].get_config()
    layer_config['output_mode'] = 'prediction'
    test_prednet = PredNet(weights=train_model.layers[1].get_weights(), **layer_config)
    
    input_shape = list(train_model.input_shape[1:])
    input_shape[0] = NT
    inputs = Input(shape=tuple(input_shape))
    predictions = test_prednet(inputs)
    test_model = Model(inputs=inputs, outputs=predictions)
    print("Model loaded successfully!")
    
    # Load Moving MNIST data
    print(f"\nLoading Moving MNIST from {MNIST_DATA_PATH}...")
    X_raw = np.load(MNIST_DATA_PATH)  # (20, 10000, 64, 64)
    X_raw = np.transpose(X_raw, [1, 0, 2, 3])  # (10000, 20, 64, 64)
    print(f"Raw data shape: {X_raw.shape}")
    
    # Select random sequences
    np.random.seed(42)
    indices = np.random.choice(X_raw.shape[0], NUM_SAMPLES, replace=False)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Process and evaluate each sequence
    print(f"\nProcessing {NUM_SAMPLES} sequences...")
    
    for i, idx in enumerate(indices):
        print(f"\nSequence {i+1}/{NUM_SAMPLES} (index {idx}):")
        
        # Preprocess
        X_seq = preprocess_sequence(X_raw[idx, :NT])  # (nt, 3, 128, 160)
        X_batch = X_seq[np.newaxis, ...]  # (1, nt, 3, 128, 160)
        
        # Predict
        X_hat = test_model.predict(X_batch, verbose=0)
        
        # Compute MSE
        mse = np.mean((X_batch[:, 1:] - X_hat[:, 1:])**2)
        print(f"  MSE: {mse:.6f}")
        
        # Plot
        save_path = os.path.join(OUTPUT_DIR, f'mnist_prediction_{idx}.png')
        plot_predictions(X_seq, X_hat[0], save_path, sequence_idx=idx)
    
    print("\n" + "=" * 50)
    print(f"Done! Results saved to {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == '__main__':
    main()

