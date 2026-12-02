NVCC        = /usr/local/cuda-13.0/bin/nvcc
NVCC_FLAGS  = -std=c++11 -arch=sm_89 -lineinfo --ptxas-options=-v

# PIE 相关标志：Ubuntu 24.04 默认启用 PIE 链接，必须统一加上
# -Xcompiler 把选项透传给宿主编译器/链接器
PIE_CFLAGS  = -Xcompiler -fPIE
PIE_LDFLAGS = -Xcompiler -pie

##################################################################

## Project file structure ##

SRC_DIR    = src
OBJ_DIR    = bin
INC_DIR    = include
LIB_DIR    = /usr/local/cuda/lib64
OUT_DIR    = out
RECORD_DIR = data

##################################################################

## Compile ##

# 编译宿主机 cpp 文件
$(OBJ_DIR)/%.o : ./%.cpp
	@$(NVCC) $(NVCC_FLAGS) $(PIE_CFLAGS) -x c++ -c $< -o $@

# 编译 CUDA 源文件
$(OBJ_DIR)/%.o : $(SRC_DIR)/%.cu $(INC_DIR)/%.cuh
	@$(NVCC) $(NVCC_FLAGS) $(PIE_CFLAGS) -x cu -c $< -o $@

# 链接主程序
gemm: $(OBJ_DIR)/gemm_main.o $(OBJ_DIR)/gemm.o
	@$(NVCC) $(NVCC_FLAGS) $(PIE_LDFLAGS) $^ -o $(OUT_DIR)/$@

# cuBLAS 示例（一步编译+链接，需同时加编译和链接标志）
cublas:
	@$(NVCC) $(NVCC_FLAGS) $(PIE_CFLAGS) $(PIE_LDFLAGS) -lcublasLt $(SRC_DIR)/cublas.cu -o $(OUT_DIR)/cublas

cublas_run:
	$(OUT_DIR)/cublas 100

# FP8 baseline
baseline:
	@$(NVCC) $(NVCC_FLAGS) $(PIE_CFLAGS) $(PIE_LDFLAGS) $(SRC_DIR)/matmul-fp8-v0.cu -o $(OUT_DIR)/baseline -arch=compute_89 -code=sm_89

gemm_test:
	$(OUT_DIR)/gemm 128 128 128 2 1 0 0

gemm_run:
	$(OUT_DIR)/gemm 4096 4096 4096 1 0 0 0

baseline_run:
	$(OUT_DIR)/baseline

clean:
	@rm -f $(OBJ_DIR)/*
	@rm -f $(OUT_DIR)/*
	@rm -f $(RECORD_DIR)/*

obj_clean:
	@rm -f $(OBJ_DIR)/*

out_clean:
	@rm -f $(OUT_DIR)/*

record_clean:
	@rm -f $(RECORD_DIR)/*