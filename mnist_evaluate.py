'''
Evaluate trained PredNet on Moving MNIST sequences.
Calculates mean-squared error and plots predictions.

Moving MNIST data format: (20, num_sequences, 64, 64)
    - 20 frames per sequence
    - 10000 test sequences
    - 64x64 grayscale images
'''

import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from keras import backend as K
from keras.models import Model, model_from_json
from keras.layers import Input

from prednet import PredNet
from kitti_settings import WEIGHTS_DIR


# ============ Configuration ============
MNIST_DATA_PATH = './mnist_test_seq.npy'
RESULTS_SAVE_DIR = './mnist_results/'

# Evaluation settings
n_plot = 40  # Number of prediction plots to save
batch_size = 10
nt = 10  # Number of timesteps to evaluate

# Target dimensions to match KITTI model
TARGET_HEIGHT = 128
TARGET_WIDTH = 160
TARGET_CHANNELS = 3


# ============ Data Loading & Preprocessing ============
class MovingMNISTDataset:
    """
    Loads and preprocesses Moving MNIST dataset for PredNet evaluation.
    
    Moving MNIST format: (20, num_sequences, 64, 64)
    PredNet expects: (num_sequences, nt, channels, height, width) for channels_first
    """
    
    def __init__(self, data_path, nt=10, target_size=(128, 160), 
                 num_channels=3, data_format='channels_first'):
        self.data_path = data_path
        self.nt = nt
        self.target_height, self.target_width = target_size
        self.num_channels = num_channels
        self.data_format = data_format
        
        # Load data
        self.X = self._load_and_preprocess()
        
    def _load_and_preprocess(self):
        """Load Moving MNIST and preprocess to match PredNet input format."""
        print(f"Loading Moving MNIST from {self.data_path}...")
        X = np.load(self.data_path)  # (20, num_sequences, 64, 64)
        print(f"Raw data shape: {X.shape}")
        
        # Transpose to (num_sequences, 20, 64, 64)
        X = np.transpose(X, [1, 0, 2, 3])
        num_sequences, total_frames, h, w = X.shape
        print(f"Transposed shape: {X.shape}")
        
        # Take only first nt frames
        X = X[:, :self.nt, :, :]  # (num_sequences, nt, 64, 64)
        print(f"After selecting {self.nt} frames: {X.shape}")
        
        # Normalize to [0, 1]
        X = X.astype(np.float32) / 255.0
        
        # Resize and convert to RGB
        print(f"Resizing to {self.target_height}x{self.target_width} and converting to {self.num_channels} channels...")
        X_processed = self._resize_and_convert(X)
        
        return X_processed
    
    def _resize_and_convert(self, X):
        """
        Resize images and convert grayscale to RGB.
        
        Input: (num_sequences, nt, 64, 64) grayscale
        Output: (num_sequences, nt, channels, height, width) if channels_first
                (num_sequences, nt, height, width, channels) if channels_last
        """
        num_sequences, nt, h, w = X.shape
        
        if self.data_format == 'channels_first':
            X_out = np.zeros((num_sequences, nt, self.num_channels, 
                             self.target_height, self.target_width), dtype=np.float32)
        else:
            X_out = np.zeros((num_sequences, nt, self.target_height, 
                             self.target_width, self.num_channels), dtype=np.float32)
        
        for i in range(num_sequences):
            if i % 1000 == 0:
                print(f"  Processing sequence {i}/{num_sequences}...")
            for t in range(nt):
                # Get frame and convert to PIL Image
                frame = X[i, t]  # (64, 64)
                frame_uint8 = (frame * 255).astype(np.uint8)
                pil_img = Image.fromarray(frame_uint8, mode='L')
                
                # Resize using LANCZOS interpolation
                pil_img_resized = pil_img.resize(
                    (self.target_width, self.target_height), 
                    Image.LANCZOS
                )
                
                # Convert back to numpy and normalize
                frame_resized = np.array(pil_img_resized).astype(np.float32) / 255.0
                
                # Convert grayscale to RGB by replicating channels
                if self.data_format == 'channels_first':
                    for c in range(self.num_channels):
                        X_out[i, t, c] = frame_resized
                else:
                    for c in range(self.num_channels):
                        X_out[i, t, :, :, c] = frame_resized
        
        print(f"Final preprocessed shape: {X_out.shape}")
        return X_out
    
    def get_data(self, max_sequences=None):
        """Return preprocessed data, optionally limiting number of sequences."""
        if max_sequences is not None:
            return self.X[:max_sequences]
        return self.X


def load_prednet_model(weights_file, json_file, nt, data_format='channels_first'):
    """Load trained PredNet model and create a testing model for predictions."""
    print(f"Loading model from {json_file}...")
    with open(json_file, 'r') as f:
        json_string = f.read()
    
    train_model = model_from_json(json_string, custom_objects={'PredNet': PredNet})
    print(f"Loading weights from {weights_file}...")
    train_model.load_weights(weights_file)
    
    # Create testing model (to output predictions instead of errors)
    layer_config = train_model.layers[1].get_config()
    layer_config['output_mode'] = 'prediction'
    test_prednet = PredNet(weights=train_model.layers[1].get_weights(), **layer_config)
    
    # Build test model with specified number of timesteps
    input_shape = list(train_model.input_shape[1:])
    input_shape[0] = nt  # Set number of timesteps
    inputs = Input(shape=tuple(input_shape))
    predictions = test_prednet(inputs)
    test_model = Model(inputs=inputs, outputs=predictions)
    
    print(f"Model loaded. Input shape: {input_shape}")
    return test_model, data_format


def evaluate_model(test_model, X_test, batch_size, data_format='channels_first'):
    """Run model predictions and compute MSE metrics."""
    print(f"Running predictions on {X_test.shape[0]} sequences...")
    X_hat = test_model.predict(X_test, batch_size=batch_size, verbose=1)
    
    # Convert to channels_last for easier visualization
    if data_format == 'channels_first':
        X_test_vis = np.transpose(X_test, (0, 1, 3, 4, 2))
        X_hat_vis = np.transpose(X_hat, (0, 1, 3, 4, 2))
    else:
        X_test_vis = X_test
        X_hat_vis = X_hat
    
    # Compute MSE metrics
    # Look at all timesteps except the first (since first prediction is essentially copying input)
    mse_model = np.mean((X_test[:, 1:] - X_hat[:, 1:])**2)
    mse_prev = np.mean((X_test[:, :-1] - X_test[:, 1:])**2)  # Baseline: use previous frame
    
    print(f"\n{'='*50}")
    print("Evaluation Results")
    print(f"{'='*50}")
    print(f"Model MSE: {mse_model:.6f}")
    print(f"Previous Frame MSE (baseline): {mse_prev:.6f}")
    print(f"Improvement over baseline: {(mse_prev - mse_model) / mse_prev * 100:.2f}%")
    print(f"{'='*50}\n")
    
    return X_hat, X_test_vis, X_hat_vis, mse_model, mse_prev


def plot_predictions(X_test, X_hat, save_dir, n_plot=40, nt=10):
    """Plot and save prediction comparisons."""
    print(f"Generating {n_plot} prediction plots...")
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    aspect_ratio = float(X_hat.shape[2]) / X_hat.shape[3]
    
    # Randomly select sequences to plot
    plot_idx = np.random.permutation(X_test.shape[0])[:n_plot]
    
    for idx, i in enumerate(plot_idx):
        fig = plt.figure(figsize=(nt * 2, 4 * aspect_ratio))
        gs = gridspec.GridSpec(2, nt)
        gs.update(wspace=0.05, hspace=0.05)
        
        for t in range(nt):
            # Actual frame
            ax1 = plt.subplot(gs[t])
            ax1.imshow(X_test[i, t], interpolation='none')
            ax1.axis('off')
            if t == 0:
                ax1.set_ylabel('Actual', fontsize=12)
            
            # Predicted frame
            ax2 = plt.subplot(gs[t + nt])
            ax2.imshow(X_hat[i, t], interpolation='none')
            ax2.axis('off')
            if t == 0:
                ax2.set_ylabel('Predicted', fontsize=12)
        
        plt.suptitle(f'Sequence {i}', fontsize=14)
        plt.savefig(os.path.join(save_dir, f'plot_{i}.png'), 
                   bbox_inches='tight', dpi=100)
        plt.close()
        
        if (idx + 1) % 10 == 0:
            print(f"  Saved {idx + 1}/{n_plot} plots...")
    
    print(f"Plots saved to {save_dir}")


def main():
    """Main evaluation function."""
    print("="*60)
    print("PredNet Evaluation on Moving MNIST")
    print("="*60 + "\n")
    
    # Paths
    weights_file = os.path.join(WEIGHTS_DIR, 'tensorflow_weights/prednet_kitti_weights.hdf5')
    json_file = os.path.join(WEIGHTS_DIR, 'prednet_kitti_model.json')
    
    # Check if files exist
    if not os.path.exists(MNIST_DATA_PATH):
        raise FileNotFoundError(f"Moving MNIST data not found at {MNIST_DATA_PATH}")
    if not os.path.exists(weights_file):
        raise FileNotFoundError(f"Weights file not found at {weights_file}")
    if not os.path.exists(json_file):
        raise FileNotFoundError(f"Model JSON not found at {json_file}")
    
    # Load and preprocess Moving MNIST data
    mnist_dataset = MovingMNISTDataset(
        data_path=MNIST_DATA_PATH,
        nt=nt,
        target_size=(TARGET_HEIGHT, TARGET_WIDTH),
        num_channels=TARGET_CHANNELS,
        data_format='channels_first'
    )
    
    # Get test data (limit to first 1000 sequences for faster evaluation)
    # Set to None to use all 10000 sequences
    X_test = mnist_dataset.get_data(max_sequences=1000)
    print(f"Using {X_test.shape[0]} sequences for evaluation\n")
    
    # Load model
    test_model, data_format = load_prednet_model(weights_file, json_file, nt)
    
    # Evaluate
    X_hat, X_test_vis, X_hat_vis, mse_model, mse_prev = evaluate_model(
        test_model, X_test, batch_size, data_format
    )
    
    # Save results
    if not os.path.exists(RESULTS_SAVE_DIR):
        os.makedirs(RESULTS_SAVE_DIR)
    
    results_file = os.path.join(RESULTS_SAVE_DIR, 'prediction_scores.txt')
    with open(results_file, 'w') as f:
        f.write("PredNet Evaluation on Moving MNIST\n")
        f.write("="*40 + "\n")
        f.write(f"Number of sequences: {X_test.shape[0]}\n")
        f.write(f"Timesteps: {nt}\n")
        f.write(f"Input resolution: {TARGET_HEIGHT}x{TARGET_WIDTH}\n\n")
        f.write(f"Model MSE: {mse_model:.6f}\n")
        f.write(f"Previous Frame MSE (baseline): {mse_prev:.6f}\n")
        f.write(f"Improvement over baseline: {(mse_prev - mse_model) / mse_prev * 100:.2f}%\n")
    print(f"Results saved to {results_file}")
    
    # Plot predictions
    plot_save_dir = os.path.join(RESULTS_SAVE_DIR, 'prediction_plots/')
    plot_predictions(X_test_vis, X_hat_vis, plot_save_dir, n_plot=n_plot, nt=nt)
    
    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()

