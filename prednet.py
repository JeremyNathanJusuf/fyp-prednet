import numpy as np
import tensorflow as tf

from keras import backend as K
from keras import activations
from keras.layers import Layer, Conv2D, UpSampling2D, MaxPooling2D
from keras.layers import InputSpec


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
        # Remove unsupported kwargs from old Recurrent layer
        unsupported = ['go_backwards', 'stateful', 'unroll', 'implementation', 
                       'return_state', 'batch_input_shape', 'dtype', 'trainable']
        for key in unsupported:
            kwargs.pop(key, None)
        return func(*args, **kwargs)
    return wrapper


class PredNet(Layer):
    '''PredNet architecture - Lotter 2016.
        Stacked convolutional LSTM inspired by predictive coding principles.
        
    Note: This implementation uses channels_last format internally for CPU compatibility.
    Input/output is automatically transposed if data_format='channels_first'.
    '''
    @legacy_prednet_support
    def __init__(self, stack_sizes, R_stack_sizes,
                 A_filt_sizes, Ahat_filt_sizes, R_filt_sizes,
                 pixel_max=1., error_activation='relu', A_activation='relu',
                 LSTM_activation='tanh', LSTM_inner_activation='hard_sigmoid',
                 output_mode='error', extrap_start_time=None,
                 data_format=K.image_data_format(), 
                 return_sequences=True, **kwargs):
        self.stack_sizes = stack_sizes
        self.nb_layers = len(stack_sizes)
        assert len(R_stack_sizes) == self.nb_layers, 'len(R_stack_sizes) must equal len(stack_sizes)'
        self.R_stack_sizes = R_stack_sizes
        assert len(A_filt_sizes) == (self.nb_layers - 1), 'len(A_filt_sizes) must equal len(stack_sizes) - 1'
        self.A_filt_sizes = A_filt_sizes
        assert len(Ahat_filt_sizes) == self.nb_layers, 'len(Ahat_filt_sizes) must equal len(stack_sizes)'
        self.Ahat_filt_sizes = Ahat_filt_sizes
        assert len(R_filt_sizes) == (self.nb_layers), 'len(R_filt_sizes) must equal len(stack_sizes)'
        self.R_filt_sizes = R_filt_sizes

        self.pixel_max = pixel_max
        self.error_activation = activations.get(error_activation)
        self.A_activation = activations.get(A_activation)
        self.LSTM_activation = activations.get(LSTM_activation)
        self.LSTM_inner_activation = activations.get(LSTM_inner_activation)

        default_output_modes = ['prediction', 'error', 'all']
        layer_output_modes = [layer + str(n) for n in range(self.nb_layers) for layer in ['R', 'E', 'A', 'Ahat']]
        assert output_mode in default_output_modes + layer_output_modes, 'Invalid output_mode: ' + str(output_mode)
        self.output_mode = output_mode
        if self.output_mode in layer_output_modes:
            self.output_layer_type = self.output_mode[:-1]
            self.output_layer_num = int(self.output_mode[-1])
        else:
            self.output_layer_type = None
            self.output_layer_num = None
        self.extrap_start_time = extrap_start_time

        assert data_format in {'channels_last', 'channels_first'}, 'data_format must be in {channels_last, channels_first}'
        # Store original data_format for input/output conversion
        self.data_format = data_format
        self._needs_transpose = (data_format == 'channels_first')
        
        # Internal format is always channels_last for CPU compatibility
        self._internal_format = 'channels_last'
        self.channel_axis = -1  # channels_last
        self.row_axis = -3
        self.column_axis = -2
        
        self.return_sequences = return_sequences
        
        super(PredNet, self).__init__(**kwargs)
        self.input_spec = [InputSpec(ndim=5)]

    def compute_output_shape(self, input_shape):
        # Input shape is in original data_format
        if self.data_format == 'channels_first':
            # (batch, time, channels, height, width)
            height = input_shape[3]
            width = input_shape[4]
            channels = input_shape[2]
        else:
            # (batch, time, height, width, channels)
            height = input_shape[2]
            width = input_shape[3]
            channels = input_shape[4]
            
        if self.output_mode == 'prediction':
            if self.data_format == 'channels_first':
                out_shape = (channels, height, width)
            else:
                out_shape = (height, width, channels)
        elif self.output_mode == 'error':
            out_shape = (self.nb_layers,)
        elif self.output_mode == 'all':
            out_shape = (height * width * channels + self.nb_layers,)
        else:
            stack_str = 'R_stack_sizes' if self.output_layer_type == 'R' else 'stack_sizes'
            stack_mult = 2 if self.output_layer_type == 'E' else 1
            out_stack_size = stack_mult * getattr(self, stack_str)[self.output_layer_num]
            out_nb_row = height // 2**self.output_layer_num
            out_nb_col = width // 2**self.output_layer_num
            if self.data_format == 'channels_first':
                out_shape = (out_stack_size, out_nb_row, out_nb_col)
            else:
                out_shape = (out_nb_row, out_nb_col, out_stack_size)

        if self.return_sequences:
            return (input_shape[0], input_shape[1]) + out_shape
        else:
            return (input_shape[0],) + out_shape

    def get_initial_state(self, inputs, batch_size):
        """Create initial states with correct shapes (channels_last format)."""
        input_shape = self.input_spec[0].shape
        
        # Get dimensions based on original format
        if self.data_format == 'channels_first':
            init_nb_row = input_shape[3]
            init_nb_col = input_shape[4]
        else:
            init_nb_row = input_shape[2]
            init_nb_col = input_shape[3]

        initial_states = []
        states_to_pass = ['r', 'c', 'e']
        nlayers_to_pass = {u: self.nb_layers for u in states_to_pass}
        if self.extrap_start_time is not None:
           states_to_pass.append('ahat')
           nlayers_to_pass['ahat'] = 1
           
        for u in states_to_pass:
            for l in range(nlayers_to_pass[u]):
                ds_factor = 2 ** l
                nb_row = init_nb_row // ds_factor
                nb_col = init_nb_col // ds_factor
                if u in ['r', 'c']:
                    stack_size = self.R_stack_sizes[l]
                elif u == 'e':
                    stack_size = 2 * self.stack_sizes[l]
                elif u == 'ahat':
                    stack_size = self.stack_sizes[l]
                
                # Create state in channels_last format: (batch, height, width, channels)
                state_shape = tf.stack([batch_size, nb_row, nb_col, stack_size])
                initial_state = tf.zeros(state_shape, dtype=inputs.dtype)
                initial_states += [initial_state]

        if self.extrap_start_time is not None:
            initial_states += [tf.constant(0, dtype='int32')]
        return initial_states

    def build(self, input_shape):
        self.input_spec = [InputSpec(shape=input_shape)]
        self.conv_layers = {c: [] for c in ['i', 'f', 'c', 'o', 'a', 'ahat']}

        # All conv layers use channels_last internally
        for l in range(self.nb_layers):
            for c in ['i', 'f', 'c', 'o']:
                act = self.LSTM_activation if c == 'c' else self.LSTM_inner_activation
                self.conv_layers[c].append(Conv2D(
                    self.R_stack_sizes[l], self.R_filt_sizes[l], 
                    padding='same', activation=act, 
                    data_format='channels_last'
                ))

            act = 'relu' if l == 0 else self.A_activation
            self.conv_layers['ahat'].append(Conv2D(
                self.stack_sizes[l], self.Ahat_filt_sizes[l], 
                padding='same', activation=act, 
                data_format='channels_last'
            ))

            if l < self.nb_layers - 1:
                self.conv_layers['a'].append(Conv2D(
                    self.stack_sizes[l+1], self.A_filt_sizes[l], 
                    padding='same', activation=self.A_activation, 
                    data_format='channels_last'
                ))

        self.upsample = UpSampling2D(data_format='channels_last')
        self.pool = MaxPooling2D(data_format='channels_last')

        # Get dimensions for building layers
        if self.data_format == 'channels_first':
            nb_row, nb_col = input_shape[3], input_shape[4]
        else:
            nb_row, nb_col = input_shape[2], input_shape[3]
            
        self._trainable_weights = []
        for c in sorted(self.conv_layers.keys()):
            for l in range(len(self.conv_layers[c])):
                ds_factor = 2 ** l
                if c == 'ahat':
                    nb_channels = self.R_stack_sizes[l]
                elif c == 'a':
                    nb_channels = 2 * self.stack_sizes[l]
                else:
                    nb_channels = self.stack_sizes[l] * 2 + self.R_stack_sizes[l]
                    if l < self.nb_layers - 1:
                        nb_channels += self.R_stack_sizes[l+1]
                # Build with channels_last format: (batch, height, width, channels)
                in_shape = (input_shape[0], nb_row // ds_factor, nb_col // ds_factor, nb_channels)
                with K.name_scope('layer_' + c + '_' + str(l)):
                    self.conv_layers[c][l].build(in_shape)
                self._trainable_weights += self.conv_layers[c][l].trainable_weights

        self.states = [None] * self.nb_layers*3

        if self.extrap_start_time is not None:
            self.t_extrap = tf.Variable(self.extrap_start_time, dtype='int32', trainable=False)
            self.states += [None] * 2
            
        self.built = True

    def step(self, a, states):
        """Single timestep. All tensors are in channels_last format (batch, h, w, c)."""
        r_tm1 = states[:self.nb_layers]
        c_tm1 = states[self.nb_layers:2*self.nb_layers]
        e_tm1 = states[2*self.nb_layers:3*self.nb_layers]

        if self.extrap_start_time is not None:
            t = states[-1]
            a = tf.cond(t >= self.t_extrap, lambda: states[-2], lambda: a)

        c = []
        r = []
        e = []

        # Update R units starting from the top
        for l in reversed(range(self.nb_layers)):
            inputs_list = [r_tm1[l], e_tm1[l]]
            if l < self.nb_layers - 1:
                inputs_list.append(r_up)

            # Concatenate along channel axis (last axis for channels_last)
            inputs_concat = tf.concat(inputs_list, axis=-1)
            i = self.conv_layers['i'][l](inputs_concat)
            f = self.conv_layers['f'][l](inputs_concat)
            o = self.conv_layers['o'][l](inputs_concat)
            _c = f * c_tm1[l] + i * self.conv_layers['c'][l](inputs_concat)
            _r = o * self.LSTM_activation(_c)
            c.insert(0, _c)
            r.insert(0, _r)

            if l > 0:
                r_up = self.upsample(_r)

        # Update feedforward path starting from the bottom
        for l in range(self.nb_layers):
            ahat = self.conv_layers['ahat'][l](r[l])
            if l == 0:
                ahat = K.minimum(ahat, self.pixel_max)
                frame_prediction = ahat

            # compute errors
            e_up = self.error_activation(ahat - a)
            e_down = self.error_activation(a - ahat)

            e.append(tf.concat([e_up, e_down], axis=-1))

            if self.output_layer_num == l:
                if self.output_layer_type == 'A':
                    output = a
                elif self.output_layer_type == 'Ahat':
                    output = ahat
                elif self.output_layer_type == 'R':
                    output = r[l]
                elif self.output_layer_type == 'E':
                    output = e[l]

            if l < self.nb_layers - 1:
                a = self.conv_layers['a'][l](e[l])
                a = self.pool(a)

        if self.output_layer_type is None:
            if self.output_mode == 'prediction':
                output = frame_prediction
            else:
                all_error = None
                for l in range(self.nb_layers):
                    layer_error = K.mean(K.batch_flatten(e[l]), axis=-1, keepdims=True)
                    all_error = layer_error if l == 0 else tf.concat([all_error, layer_error], axis=-1)
                if self.output_mode == 'error':
                    output = all_error
                else:
                    output = tf.concat([K.batch_flatten(frame_prediction), all_error], axis=-1)

        states = r + c + e
        if self.extrap_start_time is not None:
            states += [frame_prediction, t + 1]
        return output, states

    def call(self, inputs):
        """Forward pass. Handles channels_first to channels_last conversion if needed."""
        # Get batch size
        batch_size = tf.shape(inputs)[0]
        
        # Convert input to channels_last if needed
        # Input: (batch, time, channels, height, width) for channels_first
        # Target: (batch, time, height, width, channels) for channels_last
        if self._needs_transpose:
            inputs = tf.transpose(inputs, [0, 1, 3, 4, 2])
        
        # Get number of timesteps from input_spec (set during build)
        timesteps = self.input_spec[0].shape[1]
        
        # Get initial states
        initial_states = self.get_initial_state(inputs, batch_size)
        
        # Run through timesteps using static unrolling
        outputs = []
        states = initial_states
        
        for t in range(timesteps):
            # Get input at timestep t: (batch, height, width, channels)
            input_t = inputs[:, t, :, :, :]
            
            # Run one step
            output_t, states = self.step(input_t, states)
            outputs.append(output_t)
        
        if self.return_sequences:
            # Stack outputs: (batch, time, ...)
            outputs = tf.stack(outputs, axis=1)
        else:
            outputs = outputs[-1]
        
        # Convert output back to channels_first if needed
        if self._needs_transpose and self.output_mode == 'prediction':
            # Output: (batch, time, height, width, channels) -> (batch, time, channels, height, width)
            if self.return_sequences:
                outputs = tf.transpose(outputs, [0, 1, 4, 2, 3])
            else:
                outputs = tf.transpose(outputs, [0, 3, 1, 2])
                
        return outputs

    def get_config(self):
        config = {'stack_sizes': self.stack_sizes,
                  'R_stack_sizes': self.R_stack_sizes,
                  'A_filt_sizes': self.A_filt_sizes,
                  'Ahat_filt_sizes': self.Ahat_filt_sizes,
                  'R_filt_sizes': self.R_filt_sizes,
                  'pixel_max': self.pixel_max,
                  'error_activation': self.error_activation.__name__,
                  'A_activation': self.A_activation.__name__,
                  'LSTM_activation': self.LSTM_activation.__name__,
                  'LSTM_inner_activation': self.LSTM_inner_activation.__name__,
                  'data_format': self.data_format,
                  'extrap_start_time': self.extrap_start_time,
                  'output_mode': self.output_mode,
                  'return_sequences': self.return_sequences}
        base_config = super(PredNet, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))
