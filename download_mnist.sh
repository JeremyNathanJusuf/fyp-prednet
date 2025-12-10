#!/bin/bash
# Download Moving MNIST test dataset

echo "Downloading Moving MNIST dataset..."
curl -k -O https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy
echo "Download complete: mnist_test_seq.npy"

