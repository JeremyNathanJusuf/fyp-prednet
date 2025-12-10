'''
Fine-tune PredNet model (pretrained on KITTI) on Moving MNIST dataset.
'''

import warnings
warnings.filterwarnings('ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
np.random.seed(123)
from PIL import Image

from keras import backend as K
from keras.models import Model, model_from_json
from keras.layers import Input, Dense, Flatten, TimeDistributed
from keras.callbacks import LearningRateScheduler, ModelCheckpoint, EarlyStopping
from keras.optimizers.legacy import Adam  # Use legacy optimizer for M1/M2 Mac compatibility
from keras.utils import Sequence

from prednet import PredNet


# ============ Configuration ============
# Paths
MNIST_DATA_PATH = './mnist_test_seq.npy'
WEIGHTS_DIR = './model_data_keras2/'
RESULTS_DIR = './mnist_finetune_results/'

# Original model files
ORIG_WEIGHTS_FILE = os.path.join(WEIGHTS_DIR, 'tensorflow_weights/prednet_kitti_weights.hdf5')
ORIG_JSON_FILE = os.path.join(WEIGHTS_DIR, 'prednet_kitti_model.json')

# Finetuned model files
FINETUNE_WEIGHTS_FILE = os.path.join(RESULTS_DIR, 'prednet_mnist_weights.hdf5')
FINETUNE_JSON_FILE = os.path.join(RESULTS_DIR, 'prednet_mnist_model.json')

# Training parameters
NB_EPOCH = 50
BATCH_SIZE = 8
NT = 10  # number of timesteps
TRAIN_VAL_SPLIT = 0.9  # 90% train, 10% validation
LEARNING_RATE = 0.0001  # Lower LR for finetuning
EARLY_STOPPING_PATIENCE = 10

# Target dimensions (must match KITTI model)
TARGET_HEIGHT = 128
TARGET_WIDTH = 160
TARGET_CHANNELS = 3


# ============ Data Generator ============
class MovingMNISTGenerator(Sequence):
    """
    Data generator for Moving MNIST sequences.
    Handles preprocessing: resize to 128x160, convert grayscale to RGB.
    """
    
    def __init__(self, X_indices, X_data, nt, batch_size=8, 
                 target_size=(128, 160), output_mode='error', shuffle=True):
        self.X_indices = X_indices
        self.X_data = X_data  # (num_sequences, 20, 64, 64)
        self.nt = nt
        self.batch_size = batch_size
        self.target_h, self.target_w = target_size
        self.output_mode = output_mode
        self.shuffle = shuffle
        
        if self.shuffle:
            np.random.shuffle(self.X_indices)
    
    def __len__(self):
        return len(self.X_indices) // self.batch_size
    
    def __getitem__(self, idx):
        batch_indices = self.X_indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        # Initialize batch
        batch_x = np.zeros((len(batch_indices), self.nt, TARGET_CHANNELS, 
                           self.target_h, self.target_w), dtype=np.float32)
        
        for i, seq_idx in enumerate(batch_indices):
            batch_x[i] = self._preprocess_sequence(self.X_data[seq_idx, :self.nt])
        
        if self.output_mode == 'error':
            batch_y = np.zeros(len(batch_indices), dtype=np.float32)
        else:  # prediction mode
            batch_y = batch_x
        
        return batch_x, batch_y
    
    def _preprocess_sequence(self, X_seq):
        """Preprocess a sequence: resize and convert to RGB."""
        X_out = np.zeros((self.nt, TARGET_CHANNELS, self.target_h, self.target_w), 
                         dtype=np.float32)
        
        for t in range(self.nt):
            frame = X_seq[t].astype(np.float32) / 255.0
            frame_uint8 = (frame * 255).astype(np.uint8)
            pil_img = Image.fromarray(frame_uint8, mode='L')
            pil_img_resized = pil_img.resize((self.target_w, self.target_h), Image.LANCZOS)
            frame_resized = np.array(pil_img_resized).astype(np.float32) / 255.0
            
            for c in range(TARGET_CHANNELS):
                X_out[t, c] = frame_resized
        
        return X_out
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.X_indices)


def prediction_loss(y_true, y_hat):
    """
    Loss function for prediction mode.
    Computes MAE between predicted and actual frames (excluding first frame).
    """
    y_true = y_true[:, 1:]  # Exclude first frame
    y_hat = y_hat[:, 1:]
    return K.mean(K.abs(y_true - y_hat))


def create_error_model(prednet, nt, input_shape):
    """Create model that outputs weighted errors (for training)."""
    # Loss weights
    layer_loss_weights = np.array([1., 0., 0., 0.])  # Weight only first layer errors
    layer_loss_weights = np.expand_dims(layer_loss_weights, 1)
    time_loss_weights = 1. / (nt - 1) * np.ones((nt, 1))
    time_loss_weights[0] = 0  # Don't weight first timestep
    
    inputs = Input(shape=(nt,) + input_shape)
    errors = prednet(inputs)  # (batch, nt, nb_layers)
    
    # Weight errors by layer
    errors_by_time = TimeDistributed(
        Dense(1, trainable=False), 
        weights=[layer_loss_weights, np.zeros(1)], 
        trainable=False
    )(errors)
    errors_by_time = Flatten()(errors_by_time)
    
    # Weight errors by time
    final_errors = Dense(
        1, 
        weights=[time_loss_weights, np.zeros(1)], 
        trainable=False
    )(errors_by_time)
    
    model = Model(inputs=inputs, outputs=final_errors)
    return model


def create_prediction_model(prednet, nt, input_shape):
    """Create model that outputs predictions (for prediction-based training)."""
    inputs = Input(shape=(nt,) + input_shape)
    predictions = prednet(inputs)
    model = Model(inputs=inputs, outputs=predictions)
    return model


def main():
    print("=" * 60)
    print("PredNet Fine-tuning on Moving MNIST")
    print("=" * 60)
    
    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Load original model
    print("\n[1/5] Loading pretrained KITTI model...")
    with open(ORIG_JSON_FILE, 'r') as f:
        json_string = f.read()
    
    orig_model = model_from_json(json_string, custom_objects={'PredNet': PredNet})
    orig_model.load_weights(ORIG_WEIGHTS_FILE)
    
    # Get PredNet layer config and weights
    layer_config = orig_model.layers[1].get_config()
    orig_weights = orig_model.layers[1].get_weights()
    
    # Create PredNet for training (error mode)
    layer_config['output_mode'] = 'error'
    layer_config['return_sequences'] = True
    prednet = PredNet(weights=orig_weights, **layer_config)
    
    # Input shape (channels_first format)
    input_shape = (TARGET_CHANNELS, TARGET_HEIGHT, TARGET_WIDTH)
    
    # Create training model
    model = create_error_model(prednet, NT, input_shape)
    model.compile(loss='mean_absolute_error', optimizer=Adam(learning_rate=LEARNING_RATE))
    
    print(f"Model compiled. Input shape: (batch, {NT}, {TARGET_CHANNELS}, {TARGET_HEIGHT}, {TARGET_WIDTH})")
    
    # Load Moving MNIST data
    print("\n[2/5] Loading Moving MNIST data...")
    X_raw = np.load(MNIST_DATA_PATH)  # (20, 10000, 64, 64)
    X_raw = np.transpose(X_raw, [1, 0, 2, 3])  # (10000, 20, 64, 64)
    num_sequences = X_raw.shape[0]
    print(f"Loaded {num_sequences} sequences")
    
    # Split into train/val
    print("\n[3/5] Creating train/val split...")
    indices = np.arange(num_sequences)
    np.random.shuffle(indices)
    
    split_idx = int(num_sequences * TRAIN_VAL_SPLIT)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    print(f"Training sequences: {len(train_indices)}")
    print(f"Validation sequences: {len(val_indices)}")
    
    # Create data generators
    train_generator = MovingMNISTGenerator(
        train_indices, X_raw, NT, 
        batch_size=BATCH_SIZE, 
        output_mode='error',
        shuffle=True
    )
    val_generator = MovingMNISTGenerator(
        val_indices, X_raw, NT, 
        batch_size=BATCH_SIZE, 
        output_mode='error',
        shuffle=False
    )
    
    print(f"Training batches per epoch: {len(train_generator)}")
    print(f"Validation batches per epoch: {len(val_generator)}")
    
    # Callbacks
    print("\n[4/5] Setting up training...")
    
    def lr_schedule(epoch):
        """Learning rate schedule with decay."""
        if epoch < 25:
            return LEARNING_RATE
        elif epoch < 40:
            return LEARNING_RATE * 0.5
        else:
            return LEARNING_RATE * 0.1
    
    callbacks = [
        LearningRateScheduler(lr_schedule, verbose=1),
        ModelCheckpoint(
            filepath=FINETUNE_WEIGHTS_FILE,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    # Train
    print("\n[5/5] Training...")
    print("-" * 60)
    
    history = model.fit(
        train_generator,
        epochs=NB_EPOCH,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    
    # Save model architecture
    json_string = model.to_json()
    with open(FINETUNE_JSON_FILE, "w") as f:
        f.write(json_string)
    print(f"\nModel saved to:")
    print(f"  - Weights: {FINETUNE_WEIGHTS_FILE}")
    print(f"  - Architecture: {FINETUNE_JSON_FILE}")
    
    # Print training summary
    print(f"\nTraining Summary:")
    print(f"  - Final train loss: {history.history['loss'][-1]:.6f}")
    print(f"  - Final val loss: {history.history['val_loss'][-1]:.6f}")
    print(f"  - Best val loss: {min(history.history['val_loss']):.6f}")
    
    # Save training history
    history_file = os.path.join(RESULTS_DIR, 'training_history.npy')
    np.save(history_file, history.history)
    print(f"  - History saved to: {history_file}")


if __name__ == '__main__':
    main()

