#include "mlp.h++"
#include <vector>
#include <cstdint>
#include <iostream>
#include <Eigen/Dense>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <stdexcept>

const int batchSize = 64;
const int size = 32;
const float lr = 0.01f;
const int channels = 3;
const int batchesTr = 15000;
const int batchesTe = 20;
const int batchesCi = 2;
const int nImages = 10000;
std::string fNameTe = "./data/cifar-10-batches-bin/test_batch.bin";
std::string fNameTr = "./data/cifar-10-batches-bin/data_batch_1.bin";
std::string fNameCi = "./data/cifar-10-batches-bin/data_batch_3.bin";
std::string dNameCo = "./compressed/";
std::string fNameOutput = "./network/output.bin";

Eigen::MatrixXf collect_batch(std::ifstream &file) {

    const size_t pixels = size * size * channels;
    Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic> raw(pixels + 1, batchSize);
    file.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(uint8_t));
    Eigen::MatrixXf dataset = raw.bottomRows(pixels).cast<float>() / 255.0f;

    return dataset;
}



void save_images(
    const Eigen::MatrixXf& batch
) {
    constexpr int width = 32;
    constexpr int height = 32;
    constexpr int pixels = width * height;

    constexpr int rowSize = (width * 3 + 3) & ~3;
    constexpr int dataSize = rowSize * height;
    constexpr int fileSize = 54 + dataSize;

    if (batch.rows() != pixels * 3) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    std::filesystem::create_directories(dNameCo);

    static size_t imageIdx = 0;

    for (Eigen::Index b = 0; b < batch.cols(); b++) {

        std::string path = dNameCo + "/" +
                           std::to_string(imageIdx++) + ".bmp";

        std::ofstream file(path, std::ios::binary);

        if (!file) {
            throw std::runtime_error("Cannot open: " + path);
        }

        // BMP header (54 bytes)
        uint8_t header[54] = {};

        auto write32 = [&](int offset, uint32_t value) {
            for (int i = 0; i < 4; i++) {
                header[offset + i] = (value >> (8 * i)) & 0xFF;
            }
        };

        header[0] = 'B';
        header[1] = 'M';

        write32(2, fileSize);
        write32(10, 54);
        write32(14, 40);
        write32(18, width);
        write32(22, height);

        header[26] = 1;   // Colour planes
        header[28] = 24;  // Bits per pixel

        write32(34, dataSize);

        file.write(
            reinterpret_cast<const char*>(header), 54
        );

        uint8_t row[rowSize] = {};

        // BMP stores rows bottom-to-top
        for (int y = height - 1; y >= 0; y--) {

            for (int x = 0; x < width; x++) {

                int p = y * width + x;

                // BMP stores channels in BGR order
                for (int c = 0; c < 3; c++) {

                    float value = batch((2 - c) * pixels + p, b);

                    row[x * 3 + c] = static_cast<uint8_t>(
                        std::round(
                            std::clamp(value, 0.0f, 1.0f) * 255.0f
                        )
                    );
                }
            }

            file.write(
                reinterpret_cast<const char*>(row), rowSize
            );
        }

        if (!file) {
            throw std::runtime_error("Write failure: " + path);
        }
    }
}

int main(int argc, char* argv[]) {


    //Initialisation
    std::vector<size_t> dims = {
        size * size * channels,
        (size * size * channels) / 2,
        (size * size * channels) / 4,
        (size * size * channels) / 2,
        size * size * channels,
    };

    std::vector<MLP::ACTIVATION_FUNCTION> act = {
        MLP::ACTIVATION_FUNCTION::RELU,
        MLP::ACTIVATION_FUNCTION::RELU,
        MLP::ACTIVATION_FUNCTION::RELU,
        MLP::ACTIVATION_FUNCTION::SIGMOID,
    
    };

    std::vector<MLP::INITIALISATION> init = {
        MLP::INITIALISATION::HE_KAIMING,
        MLP::INITIALISATION::HE_KAIMING,
        MLP::INITIALISATION::HE_KAIMING,
        MLP::INITIALISATION::XAVIER_UNIFORM,
    };

    MLP::MLP mlp(dims, act, init);

    std::ifstream fileTe(fNameTe, std::ios::binary);
    if(!fileTe) {
        std::cout << "Train file open failure: " << fNameTe << "\n";
        return 3;
    }

    std::ifstream fileTr(fNameTr, std::ios::binary);
    if(!fileTr) {
        std::cout << "Test file open failure: " << fNameTr << "\n";
        return 4;
    }


    std::ifstream fileCo(fNameCi, std::ios::binary);
    if(!fileCo) {
        std::cout << "Compression file open failure: " << fNameCi << "\n";
        return 5;
    }

    //Training
    for(size_t i = 0; i < batchesTr; i++) {

        if((i % (nImages / batchSize)) == 0) {
            fileTr.clear();
            fileTr.seekg(0, std::ios::beg);
        }


        Eigen::MatrixXf dataset = collect_batch(fileTr);
        mlp.forward(dataset);
        mlp.backward(dataset, lr);
    }
    std::cout << "Trained\n";
    mlp.save(fNameOutput);

    //Testing
    for(size_t i = 0; i < batchesTe; i++) {


        if((i % (nImages / batchSize)) == 0) {
            fileTr.clear();
            fileTr.seekg(0, std::ios::beg);
        }

        Eigen::MatrixXf dataset = collect_batch(fileTe);
        mlp.forward(dataset);
        float mse = mlp.mse(dataset);

        std::cout << "\tBatch: " << i << " | MSE: " << mse << "\n";
    }
    std::cout << "Tested\n";

    //Compression
    for(size_t i = 0; i < batchesCi; i++) {


        if((i % (nImages / batchSize)) == 0) {
            fileTr.clear();
            fileTr.seekg(0, std::ios::beg);
        }

        Eigen::MatrixXf dataset = collect_batch(fileCo);
        mlp.forward(dataset);
        save_images(mlp.output());
    }
    std::cout << "Compressed\n";
    return 0;
}






