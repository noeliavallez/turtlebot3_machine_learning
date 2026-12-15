# TurtleBot3 Machine Learning – DQN optimizado

Implementación optimizada de aprendizaje por refuerzo mediante redes Deep Q-Network (DQN) para la navegación autónoma del TurtleBot3 con ROS Noetic, Gazebo, TensorFlow y Keras.

Este proyecto se basa en el [repositorio original de ROBOTIS](https://github.com/ROBOTIS-GIT/turtlebot3_machine_learning) e introduce optimizaciones destinadas a reducir la sobrecarga computacional y mejorar la gestión de memoria durante el entrenamiento tanto en CPU como en GPU.

## Requisitos

- Ubuntu 20.04 y ROS Noetic.
- Python 3.8.
- Espacio de trabajo Catkin (`~/catkin_ws`).
- Paquetes de descripción y simulación de TurtleBot3, incluido Gazebo y los modelos de objetivos de los escenarios.
- (Opcional) Controlador NVIDIA y bibliotecas CUDA y cuDNN compatibles para el entrenamiento en GPU.

## 1. Instalar TensorFlow, Keras y las dependencias de Python

```bash
sudo apt-get update
```

```bash
sudo apt install -y python3-pip python3-psycopg2 python3-pyqtgraph
```


```bash
pip install --user --upgrade \
  pyOpenSSL==24.2.1 \
  numpy==1.23.5 \
  pandas==2.0.3 \
  protobuf==3.19.6 \
  tensorflow==2.10.1 \
  keras==2.10.0
```

Alternativa:

```bash
wget -c https://files.pythonhosted.org/packages/18/8b/35d0eacfc3eb6ef2dec2f76a9011431401d6f95be5ef11b4d1c4c6ba8b27/tensorflow-2.10.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

python3.8 -m pip install --user --upgrade \
  pyOpenSSL==24.2.1 \
  numpy==1.23.5 \
  pandas==2.0.3 \
  protobuf==3.19.6 \
  ./tensorflow-2.10.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
  keras==2.10.0
```

## 2. Verificar las dependencias

```bash
source /opt/ros/noetic/setup.bash
/usr/bin/python3 -c "import rospy, tf, gazebo_msgs, tensorflow, keras, pandas, psycopg2, pyqtgraph; print('OK')"
```

Resultado esperado (pueden aparecer mensajes adicionales de TensorFlow):

```text
OK
```

## 3. Descargar y compilar el repositorio

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws/src

git clone https://github.com/noeliavallez/turtlebot3_machine_learning.git

cd ~/catkin_ws
catkin_make
source ~/catkin_ws/devel/setup.bash
```

Si el paso anterior falla al compilar, ejecutar antes:

```bash
source /opt/ros/noetic/setup.bash

sudo apt install -y curl

curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | sudo apt-key add -

sudo apt install -y \
  ros-noetic-tf \
  ros-noetic-gazebo-msgs \
  ros-noetic-gazebo-ros-pkgs \
  ros-noetic-gazebo-ros-control \
  ros-noetic-turtlebot3 \
  ros-noetic-turtlebot3-msgs \
  ros-noetic-turtlebot3-gazebo \
  ros-noetic-cmake-modules \
  ros-noetic-pcl-ros \
  ros-noetic-pcl-conversions \
  ros-noetic-cv-bridge \
  ros-noetic-image-transport \
  ros-noetic-resource-retriever \
  ros-noetic-dynamic-reconfigure \
  libtinyxml-dev \
  libopencv-dev \
  libeigen3-dev \
  gazebo11 \
  libgazebo11-dev
```

```bash
# Si turtlebot3_simulations no está en src
#sudo apt install -y ros-noetic-turtlebot3-simulations

cd ~/catkin_ws/src
git clone -b noetic-devel https://github.com/QualiaT/ar_track_alvar.git
git clone -b noetic https://github.com/ROBOTIS-GIT/turtlebot3_applications_msgs.git

cd ~/catkin_ws

touch src/turtlebot3_applications/turtlebot3_panorama/CATKIN_IGNORE

rosdep update --include-eol-distros
rosdep install --from-paths src --ignore-src --rosdistro noetic -r -y

catkin_make --force-cmake
source ~/catkin_ws/devel/setup.bash

# Si turtlebot3_simulations no está en src
#ln -s /opt/ros/noetic/share/turtlebot3_gazebo ~/catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo
```

Comprobar que ROS encuentra el paquete DQN:

```bash
source ~/catkin_ws/devel/setup.bash
rospack find turtlebot3_dqn
rospack find turtlebot3_gazebo
```

## 4. Configurar el número de muestras del LiDAR

El entorno DQN utiliza un número reducido de muestras LiDAR, por lo que se debe modificar la descripción de Gazebo del TurtleBot3 Burger para utilizar 24 muestras en lugar de 360.

```bash
cd "$(rospack find turtlebot3_description)/urdf"

sudo cp -n turtlebot3_burger.gazebo.xacro turtlebot3_burger.gazebo.xacro.bak

sudo sed -i 's/<samples>360<\/samples>/<samples>24<\/samples>/' turtlebot3_burger.gazebo.xacro
```

Comprobar la configuración del LiDAR

```bash
grep -n -A 4 '<samples>' turtlebot3_burger.gazebo.xacro
```

El resultado debe contener:

```xml
<samples>24</samples>
```

## 5. Ejecutar el entrenamiento DQN

Abrir tres terminales independientes. Iniciar primero la simulación y esperar a que aparezca el robot.

### Terminal 1 – Simulación de Gazebo

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
export TURTLEBOT3_MODEL=burger

roslaunch turtlebot3_dqn turtlebot3_environment.launch stage:=1
```

### Terminal 2 – Visualización de los resultados del entrenamiento

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

roslaunch turtlebot3_dqn result_graph.launch
```

### Terminal 3 – Entrenamiento DQN

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

export TF_CPP_MIN_LOG_LEVEL=2
export TF_FORCE_GPU_ALLOW_GROWTH=true

DQN_PATH=$(rospack find turtlebot3_dqn)
export PYTHONPATH="$DQN_PATH:$DQN_PATH/src:$DQN_PATH/nodes:$DQN_PATH/nodes/utils:$PYTHONPATH"

roslaunch turtlebot3_dqn turtlebot3_dqn.launch stage:=1
```

## 6. Configuración del DQN

Los parámetros de entrenamiento se definen en `turtlebot3_dqn/nodes/turtlebot3_dqn.py`.

Configuración recomendada para este entorno:

| Parámetro | Valor |
| --- | ---: |
| Muestras LiDAR | 24 |
| Tamaño del lote (batch size) | 64 |
| Experiencias mínimas antes de entrenar | 64 |
| Capacidad del Replay Buffer | 400.000 |
| Escenario inicial | 1 |

Para comprobar la configuración local:

```bash
cd ~/catkin_ws/src/turtlebot3_machine_learning/turtlebot3_dqn/nodes
grep -nE 'self.batch_size|self.train_start|deque\(maxlen=' turtlebot3_dqn.py
```

La configuración prevista del búfer es `self.memory = deque(maxlen=400000)`. Si la versión descargada difiere, actualizar este valor antes de entrenar. Una vez lleno, el búfer elimina automáticamente las experiencias más antiguas.


## 7. Ejecutar el test

Abrir tres terminales independientes. Iniciar primero la simulación y esperar a que aparezca el robot.

### Terminal 1 – Simulación de Gazebo

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
export TURTLEBOT3_MODEL=burger

roslaunch turtlebot3_dqn turtlebot3_environment.launch stage:=1
```

### Terminal 2 – Visualización de los resultados del test

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

roslaunch turtlebot3_dqn result_graph.launch
```

### Terminal 3 – Test del modelo DQN

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash

export TF_CPP_MIN_LOG_LEVEL=2
export TF_FORCE_GPU_ALLOW_GROWTH=true

DQN_PATH=$(rospack find turtlebot3_dqn)
export PYTHONPATH="$DQN_PATH:$DQN_PATH/src:$DQN_PATH/nodes:$DQN_PATH/nodes/utils:$PYTHONPATH"

roslaunch turtlebot3_dqn turtlebot3_dqn_test.launch stage:=1 episodes:=100
```
