NVCC ?= nvcc
ARCH ?= sm_86
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
HEADERS := $(wildcard *.cuh *.hpp)
.PHONY: all check bench clean
all: edt

edt: main.cu $(HEADERS) Makefile
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) main.cu -o $@

check: edt
	./edt --check

bench: edt
	./edt --sweep --percent 1 --warmup 10 --repeats 100 --breakdown

clean:
	rm -f edt
