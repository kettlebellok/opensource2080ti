obj-m += tu102_drv.o

KDIR      ?= /lib/modules/$(shell uname -r)/build
PWD       := $(shell pwd)
CC        ?= gcc
AR        ?= ar
NVCC      ?= /home/sa/opt/buildenv/bin/nvcc
CFLAGS    := -Wall -Wextra -O2
SIGN_FILE ?= $(KDIR)/scripts/sign-file
MOK_PRIV  ?= /var/lib/shim-signed/mok/MOK.priv
MOK_DER   ?= /var/lib/shim-signed/mok/MOK.der

.PHONY: all clean sign

all: tu102_ctl libmycuda.a kernels.cubin mycuda_test
	$(MAKE) -C $(KDIR) M=$(PWD) modules

tu102_ctl: tu102_ctl.c tu102_uapi.h
	$(CC) $(CFLAGS) -o $@ tu102_ctl.c

mycuda.o: mycuda.c mycuda.h tu102_uapi.h
	$(CC) $(CFLAGS) -c -o $@ mycuda.c

libmycuda.a: mycuda.o
	$(AR) rcs $@ $^

mycuda_test: mycuda_test.c mycuda.h libmycuda.a
	$(CC) $(CFLAGS) -o $@ mycuda_test.c libmycuda.a

kernels.cubin: kernels.cu
	$(NVCC) -cubin -arch=sm_75 -o $@ $<

sign:
	$(SIGN_FILE) sha256 $(MOK_PRIV) $(MOK_DER) tu102_drv.ko

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean
	rm -f tu102_ctl mycuda.o libmycuda.a mycuda_test kernels.cubin
