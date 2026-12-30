#pragma once

#include <random>
#include <string>
#include <vector>

namespace nn {

/**
 * @brief Feedforward Multi-Layer Perceptron (MLP) with tanh activations.
 *        Used as the shared brain for all autonomous cars in the simulation.
 */
class NeuralNetwork {
public:
    NeuralNetwork() = default;
    explicit NeuralNetwork(const std::vector<int>& layerSizes);

    /// Initialize weights with Xavier-scaled random values.
    void randomize(std::mt19937& rng);

    /// Run a forward pass through the network. Outputs are in [-1, 1].
    std::vector<double> forward(const std::vector<double>& inputs) const;

    /// Run a forward pass and record all layer activations (inputs, hidden layers, outputs).
    std::vector<double> forwardWithTrace(const std::vector<double>& inputs,
                                         std::vector<std::vector<double>>& layerActivations) const;

    const std::vector<std::vector<double>>& weights() const { return weights_; }

    /// Total number of trainable parameters (weights + biases).
    size_t parameterCount() const;

    /// Flatten all weights and biases into a single vector (for neuroevolution).
    std::vector<double> getWeights() const;

    /// Load weights and biases from a flat parameter vector.
    void setWeights(const std::vector<double>& params);

    const std::vector<int>& layerSizes() const { return layerSizes_; }

    /// Save network topology and weights to a text file.
    bool save(const std::string& filepath) const;

    /// Load network topology and weights from a text file.
    bool load(const std::string& filepath);

private:
    std::vector<int> layerSizes_;
    // weights_[l] has size layerSizes_[l] * layerSizes_[l + 1]
    std::vector<std::vector<double>> weights_;
    // biases_[l] has size layerSizes_[l + 1]
    std::vector<std::vector<double>> biases_;
};

} // namespace nn

