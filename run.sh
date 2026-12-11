mkdir -p bin

clang++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp \
    -I./external/eigen \
    -I./external/cereal-1.3.2/include \
    -I./include \
    ./src/main.c++ -o ./bin/out

./bin/out