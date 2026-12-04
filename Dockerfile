FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ ninja-build && rm -rf /var/lib/apt/lists/*
WORKDIR /source
COPY . .
ARG CUDA_ARCHITECTURES=120
ARG BUILD_JOBS=3
RUN --mount=type=cache,id=qwen4-loop-59b7165-sm${CUDA_ARCHITECTURES},target=/build,sharing=locked \
    mkdir -p /tmp/qwen4-cuda-link \
    && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/qwen4-cuda-link/libcuda.so.1 \
    && cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} -DGGML_NATIVE=OFF \
      -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/tmp/qwen4-cuda-link \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF \
    && cmake --build /build --target llama-server --parallel ${BUILD_JOBS} \
    && mkdir -p /opt/qwen4 && cp -a /build/bin /opt/qwen4/bin \
    && rm /tmp/qwen4-cuda-link/libcuda.so.1
ENTRYPOINT ["/opt/qwen4/bin/llama-server"]
