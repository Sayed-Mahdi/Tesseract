PYTHON ?= python3
CXX ?= c++
NVCC ?= nvcc
BUILD ?= build
CUDA_FLAGS ?=
CUDA_LIBS ?= -lcublas -lcublasLt

.PHONY: check replay test native cuda
check: test replay

test:
	$(PYTHON) -B -m unittest discover -s tests -v

replay:
	$(PYTHON) -B reproduce.py

native: $(BUILD)/arithmetic.so

$(BUILD)/arithmetic.so: src/arithmetic/forward.cpp src/arithmetic/lanes.cpp
	mkdir -p $(BUILD)
	$(CXX) -std=c++17 -O3 -fno-fast-math -ffp-contract=off -mavx2 -mfma -fPIC -shared $^ -o $@

# Compile only. The GPU correctness exercise is explicitly launched by the operator.
cuda: $(BUILD)/warp_projection.so

$(BUILD)/warp_projection.so: src/cuda/warp_projection.cu
	mkdir -p $(BUILD)
	$(NVCC) --threads 1 -std=c++17 -O3 -arch=sm_120 -lineinfo -Xptxas=-v \
	    --shared -Xcompiler=-fPIC --cudart shared $(CUDA_FLAGS) $< -o $@ $(CUDA_LIBS)

