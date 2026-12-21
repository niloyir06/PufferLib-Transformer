FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ARG NVCC_ARCH=multi

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgomp1 \
        python3 python3-numpy python3-pip curl ca-certificates git util-linux \
    && rm -rf /var/lib/apt/lists/*

COPY assets/up5 /tmp/up5_build
COPY assets/gen/crucible_nc4_gen.py /opt/bench/crucible_nc4_gen.py
COPY assets/data /data
COPY tools /opt/bench

RUN mkdir -p /opt/bench/config /workspace/output \
    && cp -r /tmp/up5_build/config/. /opt/bench/config/ \
    && cp /tmp/up5_build/src/crucible_nc4.h /opt/bench/crucible_nc4.h \
    && cp /tmp/up5_build/src/bakeoff_common.h /opt/bench/bakeoff_common.h \
    && if [ "$NVCC_ARCH" = "multi" ]; then \
         GENCODE="-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_86,code=sm_86 -gencode=arch=compute_89,code=sm_89 -gencode=arch=compute_90,code=sm_90 -gencode=arch=compute_80,code=compute_80"; \
       else \
         GENCODE="-arch=$NVCC_ARCH"; \
       fi \
    && nvcc -O2 --threads 0 $GENCODE -std=c++17 \
         -I/tmp/up5_build -I/tmp/up5_build/src -I/tmp/up5_build/headless_inc \
         -I/usr/local/cuda/include -I/usr/local/cuda/include/cccl \
         -DENV_HEADER="\"crucible_nc4.h\"" -DPOL_WAYS=4 \
         -DPUFFER_ENV_NAME="\"crucible_nc4\"" \
         -DPUFFERLIB_BUILD_MAIN \
         -Xcompiler=-DPLATFORM_DESKTOP -Xcompiler=-fopenmp \
         -Xcompiler=-Wno-narrowing -Xcompiler=-Wno-unreachable-code \
         --diag-suppress=2361 --diag-suppress=111 --diag-suppress=128 \
         /tmp/up5_build/src/pufferl.cu \
         -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
         -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand \
         -lm -Xlinker=-lpthread -Xlinker=-lgomp \
         -o /opt/bench/crucible_nc4_puffer \
    && rm -rf /tmp/up5_build \
    && chmod 755 /opt/bench/crucible_nc4_puffer /opt/bench/*.sh /opt/bench/crucible_nc4_gen.py \
    && chmod -R a-w /opt/bench /data

WORKDIR /workspace
