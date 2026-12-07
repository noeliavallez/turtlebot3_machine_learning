# TurtleBot3 DQN con Docker y GPU

## 1. Construir la imagen Docker

Desde la carpeta donde está el `Dockerfile`:

```bash
docker build -t noetic-cuda-dqn:latest .
```

Para ver todo el progreso de construcción, utilizar en su lugar:

```bash
docker build --progress=plain -t noetic-cuda-dqn:latest .
```

Comprobar las imágenes:

```bash
docker images
```

## 2. Preparar la carpeta de modelos

En el ordenador anfitrión:

```bash
mkdir -p ~/turtlebot3_modelos
```

## 3. Crear y arrancar el contenedor

### Primera vez

```bash
xhost +SI:localuser:root

docker run -dit \
    --gpus all \
    --network host \
    --name ros-cuda-dqn \
    -e DISPLAY="$DISPLAY" \
    -e QT_X11_NO_MITSHM=1 \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e TF_FORCE_GPU_ALLOW_GROWTH=true \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$HOME/turtlebot3_modelos:/root/catkin_ws/src/turtlebot3_machine_learning/turtlebot3_dqn/save_model" \
    noetic-cuda-dqn:latest
```

### Siguientes veces

```bash
xhost +SI:localuser:root
docker start ros-cuda-dqn
```

## 4. Comprobar la GPU y los paquetes ROS

Entrar en Docker:

```bash
docker exec -it ros-cuda-dqn bash
```

Dentro del contenedor:

```bash
nvidia-smi
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
rospack find turtlebot3_dqn
rospack find turtlebot3_gazebo
```

## 5. Ejecutar el entrenamiento o el test

Abrir tres terminales independientes en el anfitrión. En cada una, ejecutar primero `docker exec` y después el comando `roslaunch` dentro del contenedor.

### Terminal 1 — Gazebo

```bash
docker exec -it ros-cuda-dqn bash
roslaunch turtlebot3_dqn turtlebot3_environment.launch stage:=1
```

### Terminal 2 — Gráficas

```bash
docker exec -it ros-cuda-dqn bash
roslaunch turtlebot3_dqn result_graph.launch
```

### Terminal 3 — Entrenamiento

```bash
docker exec -it ros-cuda-dqn bash
roslaunch turtlebot3_dqn turtlebot3_dqn.launch stage:=1
```

### Terminal 3 — Test del último modelo (alternativa al entrenamiento)

```bash
docker exec -it ros-cuda-dqn bash
roslaunch turtlebot3_dqn turtlebot3_dqn_test.launch stage:=1 episodes:=100
```

No ejecutar el entrenamiento y el test simultáneamente.

## 6. Persistencia de los modelos

Los modelos se guardan directamente en el ordenador anfitrión:

```text
~/turtlebot3_modelos/
├── stage_1_latest.h5
├── stage_1_latest_target.h5
├── stage_1_latest.json
└── stage_1_latest.pkl
```

