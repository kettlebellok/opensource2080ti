CUDA_DIR ?= /home/sa/opt/buildenv
CUDA_INC := $(CUDA_DIR)/targets/x86_64-linux/include
NVCC     := $(CUDA_DIR)/bin/nvcc
CC       := gcc

CFLAGS   := -O2 -Wall -Wextra -Werror -fPIC

all: libcudart.so.12 libcudart.so libcuda.so.1 libcuda.so \
     libcublas.so.12 libcublas.so libcublasLt.so.12 libcublasLt.so \
     test_shim test_cublas

mycuda_pic.o: ../mycuda.c ../mycuda.h ../tu102_uapi.h
	$(CC) $(CFLAGS) -I.. -c ../mycuda.c -o $@

libcudart_shim.o: libcudart_shim.c ../mycuda.h libcudart.ver
	$(CC) $(CFLAGS) -I$(CUDA_INC) -I.. -c libcudart_shim.c -o $@

shim_memops.o: shim_memops.cu
	$(NVCC) -O2 -arch=sm_75 -cudart shared -Xcompiler -fPIC,-Wall,-Wextra,-Werror,-fno-exceptions,-fno-rtti -c shim_memops.cu -o $@

libcudart.so.12: libcudart_shim.o mycuda_pic.o shim_memops.o libcudart.ver
	$(CC) -shared -Wl,-soname,libcudart.so.12 -Wl,--version-script=libcudart.ver \
		libcudart_shim.o mycuda_pic.o shim_memops.o -ldl -lpthread -o $@

libcudart.so: libcudart.so.12
	ln -sf libcudart.so.12 libcudart.so

libcuda_shim.o: libcuda_shim.c
	$(CC) $(CFLAGS) -I$(CUDA_INC) -c libcuda_shim.c -o $@

libcuda.so.1: libcuda_shim.o
	$(CC) -shared -Wl,-soname,libcuda.so.1 libcuda_shim.o -ldl -o $@

libcuda.so: libcuda.so.1
	ln -sf libcuda.so.1 libcuda.so

libcublas.so.12: libcublas_shim.cu cublas_shim_internal.h libcublas.ver libcudart.so
	$(NVCC) -O2 -arch=sm_75 -cudart shared -shared \
		-Xcompiler -fPIC,-Wall,-Wextra,-Werror \
		-L. -lcudart \
		-Xlinker -soname,libcublas.so.12 \
		-Xlinker --version-script=libcublas.ver \
		-Xlinker -rpath,'$$ORIGIN' \
		-o $@ libcublas_shim.cu

libcublas.so: libcublas.so.12
	ln -sf libcublas.so.12 libcublas.so

libcublasLt_shim.o: libcublasLt_shim.c cublas_shim_internal.h
	$(CC) $(CFLAGS) -I$(CUDA_INC) -c libcublasLt_shim.c -o $@

libcublasLt.so.12: libcublasLt_shim.o libcublasLt.ver libcublas.so
	$(CC) -shared -Wl,-soname,libcublasLt.so.12 -Wl,--version-script=libcublasLt.ver \
		-Wl,--no-as-needed -Wl,-rpath,'$$ORIGIN' \
		libcublasLt_shim.o -L. -lcublas -lm -o $@

libcublasLt.so: libcublasLt.so.12
	ln -sf libcublasLt.so.12 libcublasLt.so

test_shim: test_shim.cu libcudart.so libcuda.so
	$(NVCC) -O2 -arch=sm_75 -cudart shared -L. -Xlinker -rpath,'$$ORIGIN' \
		-o $@ test_shim.cu

test_cublas: test_cublas.cu libcudart.so libcublas.so libcublasLt.so
	$(NVCC) -O2 -arch=sm_75 -cudart shared -L. -lcublas -lcublasLt \
		-Xlinker -rpath,'$$ORIGIN' \
		-o $@ test_cublas.cu

clean:
	rm -f *.o libcudart.so* libcuda.so* libcublas.so* libcublasLt.so* test_shim test_cublas

.PHONY: all clean
