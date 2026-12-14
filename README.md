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

sudo apt install -y \
  ros-noetic-tf \
  ros-noetic-gazebo-msgs \
  ros-noetic-gazebo-ros-pkgs \
  ros-noetic-gazebo-ros-control \
  ros-noetic-turtlebot3 \
  ros-noetic-turtlebot3-msgs \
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

## Prueba DQN en el TurtleBot3 físico (ROS Noetic)

Usa el DQN de 28 entradas y 5 acciones, sin HER.

El PC y la Raspberry Pi deben compartir la red ROS, con ROS_MASTER_URI apuntando
al PC y direcciones accesibles desde ambos equipos. No arranques Gazebo.

### Preparar el escenario 1

Deja libre un cuadrado de 3,70 × 3,70 m entre las caras interiores de las
paredes. Coloca el robot en el centro, a 1,85 m de cada pared. Marca con
cinta el primer objetivo a 60 cm hacia delante. Las coordenadas del ejemplo
suponen que el robot parte de (0, 0) en el marco odom y mira hacia +X.
El objetivo es fijo y la prueba termina al alcanzarlo.

### Terminal 1 en el PC

```bash
source /opt/ros/noetic/setup.bash
roscore
```

### Terminal 2 en la Raspberry Pi por SSH

```bash
source /opt/ros/noetic/setup.bash
export TURTLEBOT3_MODEL=burger
roslaunch turtlebot3_bringup turtlebot3_robot.launch
```

### Terminal 3 en el PC

Compila con esta rama disponible en el espacio de trabajo de Catkin.
Comprueba la posición y orientación iniciales en la odometría.
Pulsa `Ctrl+C` para terminar la medición de frecuencia de `scan`.

```bash
source /opt/ros/noetic/setup.bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
rostopic echo -n 1 /odom
rostopic hz /scan
```

### Terminal 4 en el PC

Activa el entorno de Python del entrenamiento. Si tienes varias copias del
repositorio, ejecuta este bloque desde la raíz de esta rama para que ROS
encuentre su archivo de lanzamiento primero.

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
export ROS_PACKAGE_PATH="$PWD:$ROS_PACKAGE_PATH"
rospack find turtlebot3_dqn
roslaunch turtlebot3_dqn turtlebot3_dqn_test_real.launch stage:=1 goal_x:=0.6 goal_y:=0.0 drive:=false
```

Por defecto el nodo solo muestra predicciones. Los argumentos `goal_x` y
`goal_y` son obligatorios y se expresan en metros en el marco `odom`.
El nodo busca `save_model/stage_1_latest.h5` dentro del paquete seleccionado
para la etapa 1. Si el modelo está en otra copia del proyecto, añade
`model:=/ruta/absoluta/modelo.h5` a ambos comandos de prueba.

Comprueba que `scan` cubre 360° con el cero hacia delante, que `odom` es
correcto y que los relojes están sincronizados. El nodo toma 24 direcciones
equiespaciadas. Para habilitar `cmd_vel`, añade `drive:=true` en una zona
despejada con parada manual disponible y sin otros controladores activos.
El avance es de 0,15 m/s. La prueba dura hasta 600 ciclos y termina al llegar
a menos de 0,20 m del objetivo o detectar una lectura positiva inferior a
`stop_distance:=0.25` metros. Si faltan mensajes recientes, ordena parar
y puede reanudar la marcha al recuperarlos. Verifica que la base se detiene
si deja de recibir comandos. El umbral del láser no garantiza evitar colisiones.

Tras verificar las predicciones, detén la prueba con `Ctrl+C`. Para habilitar
el movimiento, ejecuta en la misma terminal el siguiente comando.

```bash
roslaunch turtlebot3_dqn turtlebot3_dqn_test_real.launch stage:=1 goal_x:=0.6 goal_y:=0.0 drive:=true
```
