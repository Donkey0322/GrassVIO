FROM ubuntu:22.04@sha256:f64b2ffc2f10ab8f8505aa56b2664bd846cbb9df87c7e2532e30f7667021c0e6 AS dependencies
ARG DEBIAN_FRONTEND=noninteractive
ARG BUILD_JOBS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git libeigen3-dev libepoxy-dev libgl1-mesa-dev \
    libopencv-dev libssl-dev pkg-config && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y --no-install-recommends libglew-dev libegl1-mesa-dev libx11-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /opt/Pangolin && cd /opt/Pangolin && \
    git fetch --depth=1 https://github.com/stevenlovegrove/Pangolin.git aff6883c83f3fd7e8268a9715e84266c42e2efe3 && \
    git checkout --detach FETCH_HEAD && \
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_VIDEO=OFF && \
    cmake --build build -j "${BUILD_JOBS}" && cmake --install build && ldconfig

FROM dependencies AS orbslam3
ARG ORB_BUILD_JOBS=1
RUN apt-get update && apt-get install -y --no-install-recommends libboost-serialization-dev ccache \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/ORB_SLAM3
RUN git init -q . && \
    git fetch --depth=1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git 0df83dde1c85c7ab91a0d47de7a29685d046f637 && \
    git checkout --detach FETCH_HEAD
COPY build.sh /tmp/build-orbslam3.sh
COPY rgbd_headless.cc /opt/grassvio/rgbd_headless.cc
RUN --mount=type=cache,target=/root/.cache/ccache \
    sh /tmp/build-orbslam3.sh "${ORB_BUILD_JOBS}"
ENV LD_LIBRARY_PATH=/opt/ORB_SLAM3/lib:/opt/ORB_SLAM3/Thirdparty/DBoW2/lib:/opt/ORB_SLAM3/Thirdparty/g2o/lib
