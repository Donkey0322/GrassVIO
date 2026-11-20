FROM osrf/ros:humble-desktop

SHELL ["/bin/bash", "-c"]

ARG OPENVINS_COMMIT=69488123ed9362dd44b6f28e7f4680abbff1442b

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libatlas-base-dev \
    libboost-all-dev \
    libceres-dev \
    libeigen3-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libopencv-dev \
    libsuitesparse-dev \
    python3-colcon-common-extensions \
    python3-numpy \
    python3-opencv \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/rpng/open_vins.git /opt/open_vins \
    && git -C /opt/open_vins checkout "${OPENVINS_COMMIT}" \
    && git -C /opt/open_vins submodule update --init --recursive

RUN mkdir -p /opt/openvins_ws/src \
    && ln -s /opt/open_vins /opt/openvins_ws/src/open_vins

WORKDIR /opt/openvins_ws
RUN source /opt/ros/humble/setup.bash \
    && colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

RUN printf '%s\n' \
    'source /opt/ros/humble/setup.bash' \
    'source /opt/openvins_ws/install/setup.bash' \
    >> /root/.bashrc

WORKDIR /workspace/grassvio
CMD ["/bin/bash"]
