FROM rust:slim-bookworm AS builder

# Build arg to toggle GPU support (installs CUDA/cuDNN toolkit for linking)
ARG USE_GPU=false

# Install build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      curl gcc g++ pkg-config libssl-dev xz-utils && \
    apt-get autoremove && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install CUDA toolkit and cuDNN (needed to link ORT GPU EP at build time)
ENV CUDA_DIR=/usr/local/cuda
RUN if [ "$USE_GPU" = "true" ]; then \
      CUDA_URL=https://developer.download.nvidia.com/compute/cuda/redist && \
      CUDNN_URL=https://developer.download.nvidia.com/compute/cudnn/redist && \
      mkdir -p $CUDA_DIR && \
      for pkg in \
        ${CUDA_URL}/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz \
        ${CUDA_URL}/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz \
        ${CUDA_URL}/libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.3.14-archive.tar.xz \
        ${CUDA_URL}/libcufft/linux-x86_64/libcufft-linux-x86_64-11.3.3.83-archive.tar.xz \
        ${CUDNN_URL}/cudnn/linux-x86_64/cudnn-linux-x86_64-9.20.0.48_cuda12-archive.tar.xz \
      ; do curl -fsSL "$pkg" | tar -xJf - --strip-components=1 -C $CUDA_DIR; done && \
      ldconfig; \
    fi

ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/usr/local/cuda/lib"
ENV LIBRARY_PATH="/usr/local/cuda/lib"

WORKDIR /app

COPY Cargo.toml Cargo.lock ./
COPY ./src ./src
RUN if [ "$USE_GPU" = "true" ]; then \
      cargo build --release --features gpu; \
    else \
      cargo build --release; \
    fi


## Minimal runtime image
FROM debian:bookworm-slim

ARG USE_GPU=false

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    apt-get autoremove && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install CUDA/cuDNN runtime libraries only (.so files, no toolkit)
ENV CUDA_DIR=/usr/local/cuda/lib
RUN if [ "$USE_GPU" = "true" ]; then \
      CUDA_URL=https://developer.download.nvidia.com/compute/cuda/redist && \
      CUDNN_URL=https://developer.download.nvidia.com/compute/cudnn/redist && \
      apt-get update && apt-get install -y --no-install-recommends curl xz-utils && \
      apt-get autoremove && apt-get clean && rm -rf /var/lib/apt/lists/* && \
      mkdir -p $CUDA_DIR && \
      for pkg in \
        ${CUDA_URL}/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz \
        ${CUDA_URL}/libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.3.14-archive.tar.xz \
        ${CUDA_URL}/libcufft/linux-x86_64/libcufft-linux-x86_64-11.3.3.83-archive.tar.xz \
        ${CUDNN_URL}/cudnn/linux-x86_64/cudnn-linux-x86_64-9.20.0.48_cuda12-archive.tar.xz \
      ; do curl -fsSL "$pkg" | tar -xJf - --strip-components=2 -C $CUDA_DIR --wildcards '*/lib/*.so*'; done && \
      ldconfig; \
    fi

ENV LD_LIBRARY_PATH="/usr/local/cuda/lib"

# Copy the binary and the ORT shared library bundled by the ort crate
COPY --from=builder /app/target/release/onnx_docker_compatibility /app/onnx_docker_compatibility
COPY --from=builder /app/target/release/libonnxruntime*.so* /usr/lib/x86_64-linux-gnu/
RUN ldconfig

COPY data ./data

CMD ["/app/onnx_docker_compatibility"]
