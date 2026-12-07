FROM ros:noetic-ros-base-focal

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive

# ==========================================
# 1. Dependencias del sistema
# ==========================================

RUN apt-get update && apt-get install -y \
    wget \
    build-essential \
    cmake \
    git \
    python3-catkin-tools \
    python3-pip \
    python3-psycopg2 \
    python3-pyqtgraph

# ==========================================
# 2. CUDA 11.8
# ==========================================

RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && rm cuda-keyring_1.1-1_all.deb \
    && apt-get update \
    && apt-get install -y cuda-toolkit-11-8

# ==========================================
# 3. cuDNN
# ==========================================

RUN apt-get install -y \
    libcudnn8=8.9.7.29-1+cuda11.8

ENV PATH=/usr/local/cuda-11.8/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64

# ==========================================
# 4. ROS, Gazebo y TurtleBot3
# ==========================================

RUN apt-get install -y \
    ros-noetic-tf \
    ros-noetic-gazebo-msgs \
    ros-noetic-gazebo-ros-pkgs \
    ros-noetic-gazebo-ros-control \
    ros-noetic-turtlebot3 \
    ros-noetic-turtlebot3-msgs \
    ros-noetic-turtlebot3-simulations

# ==========================================
# 5. Dependencias de Python
# ==========================================

RUN /usr/bin/python3 -m pip install --no-cache-dir --upgrade \
    pyOpenSSL==24.2.1 \
    numpy==1.23.5 \
    pandas==2.0.3 \
    protobuf==3.19.6 \
    tensorflow==2.10.1 \
    keras==2.10.0

# ==========================================
# 6. Crear workspace
# ==========================================

RUN mkdir -p /root/catkin_ws/src

WORKDIR /root/catkin_ws/src

# ==========================================
# 7. Descargar repositorio de GitHub
# ==========================================

RUN git clone -b main \
    https://github.com/noeliavallez/turtlebot3_machine_learning.git

# ==========================================
# 8. Permisos de ejecución
# ==========================================

RUN chmod +x \
    turtlebot3_machine_learning/turtlebot3_dqn/nodes/turtlebot3_dqn.py \
    turtlebot3_machine_learning/turtlebot3_dqn/nodes/turtlebot3_dqn_test.py

# ==========================================
# 9. Compilar workspace
# ==========================================

WORKDIR /root/catkin_ws

RUN source /opt/ros/noetic/setup.bash && \
    catkin_make

RUN mkdir -p /root/catkin_ws/src/turtlebot3_simulations && \
    ln -s /opt/ros/noetic/share/turtlebot3_gazebo \
    /root/catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo

# ==========================================
# 10. Configurar LiDAR a 24 muestras
# ==========================================

RUN source /opt/ros/noetic/setup.bash && \
    source /root/catkin_ws/devel/setup.bash && \
    FILE="$(rospack find turtlebot3_description)/urdf/turtlebot3_burger.gazebo.xacro" && \
    cp -n "$FILE" "$FILE.bak" && \
    sed -i 's/<samples>360<\/samples>/<samples>24<\/samples>/' "$FILE" && \
    grep -n -A 4 '<samples>' "$FILE"

# ==========================================
# 11. Variables de entorno
# ==========================================

ENV TURTLEBOT3_MODEL=burger
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV TF_FORCE_GPU_ALLOW_GROWTH=true
ENV QT_X11_NO_MITSHM=1
ENV NVIDIA_DRIVER_CAPABILITIES=all

ENV DQN_PATH=/root/catkin_ws/src/turtlebot3_machine_learning/turtlebot3_dqn

ENV PYTHONPATH="${DQN_PATH}:${DQN_PATH}/src:${DQN_PATH}/nodes:${DQN_PATH}/nodes/utils"

# ==========================================
# 12. Crear carpeta de modelos
# ==========================================

RUN mkdir -p "${DQN_PATH}/save_model"

# ==========================================
# 13. Configurar terminales
# ==========================================

RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc && \
    echo "source /root/catkin_ws/devel/setup.bash" >> /root/.bashrc

# ==========================================
# 14. Verificar instalación
# ==========================================

RUN source /opt/ros/noetic/setup.bash && \
    source /root/catkin_ws/devel/setup.bash && \
    /usr/bin/python3 -c "import rospy, tf, gazebo_msgs, tensorflow, keras, pandas, psycopg2, pyqtgraph" && \
    echo "OK: Todas las dependencias instaladas correctamente"

RUN /usr/bin/python3 -m py_compile \
    "${DQN_PATH}/nodes/turtlebot3_dqn.py" \
    "${DQN_PATH}/nodes/turtlebot3_dqn_test.py" && \
    echo "OK: Sintaxis de los scripts DQN correcta"

# ==========================================
# 15. Limpiar caché
# ==========================================

RUN rm -rf /var/lib/apt/lists/*

WORKDIR /root/catkin_ws

CMD ["bash"]

