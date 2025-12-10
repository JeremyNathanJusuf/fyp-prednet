import os
import numpy as np

from keras import backend as K
from keras.models import model_from_json


def legacy_prednet_support(func):
    """Decorator for backward compatibility with old argument names."""
    def wrapper(*args, **kwargs):
        # Handle old argument names
        if 'dim_ordering' in kwargs:
            dim_ordering = kwargs.pop('dim_ordering')
            if dim_ordering == 'tf':
                kwargs['data_format'] = 'channels_last'
            elif dim_ordering == 'th':
                kwargs['data_format'] = 'channels_first'
        if 'consume_less' in kwargs:
            consume_less = kwargs.pop('consume_less')
            mapping = {'cpu': 0, 'mem': 1, 'gpu': 2}
            kwargs['implementation'] = mapping.get(consume_less, 0)
        # Remove any unsupported kwargs that might come from old model configs
        unsupported = ['go_backwards', 'stateful', 'unroll', 'implementation', 
                       'return_state', 'batch_input_shape', 'dtype']
        for key in unsupported:
            kwargs.pop(key, None)
        return func(*args, **kwargs)
    return wrapper


# Convert old Keras (1.2) json models and weights to Keras 2.0
def convert_model_to_keras2(old_json_file, old_weights_file, new_json_file, new_weights_file):
    from prednet import PredNet
    
    with open(old_json_file, 'r') as f:
        json_string = f.read()
    
    model = model_from_json(json_string, custom_objects={'PredNet': PredNet})
    model.load_weights(old_weights_file)

    weights = model.layers[1].get_weights()
    if weights[0].shape[0] == model.layers[1].stack_sizes[1]:
        for i, w in enumerate(weights):
            if w.ndim == 4:
                weights[i] = np.transpose(w, (2, 3, 1, 0))
        model.set_weights(weights)

    model.save_weights(new_weights_file)
    json_string = model.to_json()
    with open(new_json_file, "w") as f:
        f.write(json_string)


if __name__ == '__main__':
    old_dir = './model_data/'
    new_dir = './model_data_keras2/'
    if not os.path.exists(new_dir):
        os.mkdir(new_dir)
    for w_tag in ['', '-Lall', '-extrapfinetuned']:
        m_tag = '' if w_tag == '-Lall' else w_tag
        convert_model_to_keras2(old_dir + 'prednet_kitti_model' + m_tag + '.json',
                                old_dir + 'prednet_kitti_weights' + w_tag + '.hdf5',
                                new_dir + 'prednet_kitti_model' + m_tag + '.json',
                                new_dir + 'prednet_kitti_weights' + w_tag + '.hdf5')
