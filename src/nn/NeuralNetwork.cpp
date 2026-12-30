#include "nn/NeuralNetwork.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace nn {

NeuralNetwork::NeuralNetwork(const std::vector<int>& layerSizes)
    : layerSizes_(layerSizes) {
    if (layerSizes_.size() < 2) {
        throw std::invalid_argument("NeuralNetwork requires at least 2 layers (input and output).");
    }
    for (size_t l = 0; l + 1 < layerSizes_.size(); ++l) {
        int inSize = layerSizes_[l];
        int outSize = layerSizes_[l + 1];
        weights_.emplace_back(static_cast<size_t>(inSize) * outSize, 0.0);
        biases_.emplace_back(static_cast<size_t>(outSize), 0.0);
    }
}

void NeuralNetwork::randomize(std::mt19937& rng) {
    for (size_t l = 0; l < weights_.size(); ++l) {
        double scale = std::sqrt(2.0 / static_cast<double>(layerSizes_[l] + layerSizes_[l + 1]));
        std::normal_distribution<double> dist(0.0, scale);
        for (double& w : weights_[l]) {
            w = dist(rng);
        }
        for (double& b : biases_[l]) {
            b = dist(rng) * 0.2;
        }
    }
}

std::vector<double> NeuralNetwork::forward(const std::vector<double>& inputs) const {
    if (inputs.size() != static_cast<size_t>(layerSizes_.front())) {
        throw std::invalid_argument("Input size mismatch in NeuralNetwork::forward.");
    }

    std::vector<double> current = inputs;
    for (size_t l = 0; l < weights_.size(); ++l) {
        int inSize = layerSizes_[l];
        int outSize = layerSizes_[l + 1];
        std::vector<double> next(static_cast<size_t>(outSize), 0.0);

        const auto& W = weights_[l];
        const auto& B = biases_[l];

        for (int j = 0; j < outSize; ++j) {
            double sum = B[j];
            for (int i = 0; i < inSize; ++i) {
                sum += current[i] * W[static_cast<size_t>(i) * outSize + j];
            }
            next[j] = std::tanh(sum);
        }
        current = std::move(next);
    }
    return current;
}

std::vector<double> NeuralNetwork::forwardWithTrace(
    const std::vector<double>& inputs,
    std::vector<std::vector<double>>& layerActivations) const {
    if (inputs.size() != static_cast<size_t>(layerSizes_.front())) {
        throw std::invalid_argument("Input size mismatch in NeuralNetwork::forwardWithTrace.");
    }

    layerActivations.clear();
    layerActivations.reserve(layerSizes_.size());
    layerActivations.push_back(inputs);

    for (size_t l = 0; l < weights_.size(); ++l) {
        int inSize = layerSizes_[l];
        int outSize = layerSizes_[l + 1];
        std::vector<double> next(static_cast<size_t>(outSize), 0.0);

        const auto& prev = layerActivations.back();
        const auto& W = weights_[l];
        const auto& B = biases_[l];

        for (int j = 0; j < outSize; ++j) {
            double sum = B[j];
            for (int i = 0; i < inSize; ++i) {
                sum += prev[i] * W[static_cast<size_t>(i) * outSize + j];
            }
            next[j] = std::tanh(sum);
        }
        layerActivations.push_back(std::move(next));
    }
    return layerActivations.back();
}

size_t NeuralNetwork::parameterCount() const {
    size_t count = 0;
    for (size_t l = 0; l < weights_.size(); ++l) {
        count += weights_[l].size() + biases_[l].size();
    }
    return count;
}

std::vector<double> NeuralNetwork::getWeights() const {
    std::vector<double> params;
    params.reserve(parameterCount());
    for (size_t l = 0; l < weights_.size(); ++l) {
        params.insert(params.end(), weights_[l].begin(), weights_[l].end());
        params.insert(params.end(), biases_[l].begin(), biases_[l].end());
    }
    return params;
}

void NeuralNetwork::setWeights(const std::vector<double>& params) {
    if (params.size() != parameterCount()) {
        throw std::invalid_argument("Parameter count mismatch in NeuralNetwork::setWeights.");
    }
    size_t idx = 0;
    for (size_t l = 0; l < weights_.size(); ++l) {
        for (double& w : weights_[l]) {
            w = params[idx++];
        }
        for (double& b : biases_[l]) {
            b = params[idx++];
        }
    }
}

bool NeuralNetwork::save(const std::string& filepath) const {
    std::ofstream out(filepath);
    if (!out.is_open()) {
        return false;
    }
    out << "NN_WEIGHTS_V1\n";
    out << layerSizes_.size() << "\n";
    for (size_t i = 0; i < layerSizes_.size(); ++i) {
        out << layerSizes_[i] << (i + 1 < layerSizes_.size() ? " " : "\n");
    }
    std::vector<double> params = getWeights();
    out << std::setprecision(10);
    for (size_t i = 0; i < params.size(); ++i) {
        out << params[i] << (i + 1 < params.size() ? " " : "\n");
    }
    return out.good();
}

bool NeuralNetwork::load(const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in.is_open()) {
        return false;
    }
    std::string header;
    in >> header;
    if (header != "NN_WEIGHTS_V1") {
        return false;
    }
    size_t numLayers = 0;
    in >> numLayers;
    if (numLayers < 2) {
        return false;
    }
    std::vector<int> sizes(numLayers);
    for (size_t i = 0; i < numLayers; ++i) {
        in >> sizes[i];
    }

    NeuralNetwork loaded(sizes);
    size_t total = loaded.parameterCount();
    std::vector<double> params(total);
    for (size_t i = 0; i < total; ++i) {
        if (!(in >> params[i])) {
            return false;
        }
    }
    loaded.setWeights(params);
    *this = std::move(loaded);
    return true;
}

} // namespace nn

