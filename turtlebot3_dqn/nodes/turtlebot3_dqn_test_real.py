#!/usr/bin/env python3
"""Evaluate a trained DQN on ROS 1 odometry and a full-circle laser scan."""
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import rospy
from geometry_msgs.msg import Twist
from keras.models import load_model
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from tf.transformations import euler_from_quaternion


def observation(scan, pose, goal, stage, stop_distance):
    ranges = np.asarray(scan.ranges, dtype=float)
    step = scan.angle_increment
    if (ranges.size < 24 or not math.isfinite(step) or
            not math.isfinite(scan.angle_min) or
            abs(step) * ranges.size < 2 * math.pi - 1e-4):
        raise ValueError("Se necesita un barrido de 360 grados")

    valid = (np.isfinite(ranges) & (ranges >= scan.range_min) &
             (ranges <= scan.range_max) & (ranges > 0))
    if not valid.any() or np.isneginf(ranges).any():
        raise ValueError("Barrido sin datos fiables")
    if np.any((ranges > 0) & (ranges < stop_distance)):
        raise ValueError("Obstáculo demasiado cerca")

    # Order beams from the front counterclockwise, even for scans starting at -pi.
    angles = scan.angle_min + np.arange(ranges.size) * step
    targets = np.arange(24) * (2 * math.pi / 24)
    indices = np.cos(angles[:, None] - targets).argmax(axis=0)
    beams = np.where(valid, ranges, np.where(np.isposinf(ranges), 3.5, 0))[indices]

    x, y, yaw = pose
    dx, dy = goal[0] - x, goal[1] - y
    distance = math.hypot(dx, dy)
    angle = math.atan2(dy, dx) - yaw
    heading = math.atan2(math.sin(angle), math.cos(angle))
    obstacle = [0, 0] if stage == 1 else [round(float(beams.min()), 2), beams.argmin()]
    state = np.array([*beams, round(heading, 2), round(distance, 2), *obstacle],
                     dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError("Estado inválido")
    return state, distance


def stop(pub):
    if pub is not None:
        pub.publish(Twist())


def fresh(*messages):
    now = rospy.Time.now()
    return all(msg is not None and not msg.header.stamp.is_zero() and
               0 <= (now - msg.header.stamp).to_sec() < 0.5 for msg in messages)


def store_message(latest, topic, msg):
    latest[topic] = msg


def main():
    rospy.init_node("turtlebot3_dqn_test_real")
    param = rospy.get_param
    stage = int(param("~stage", 1))
    goal = (float(param("~goal_x")), float(param("~goal_y")))
    stop_distance = float(param("~stop_distance", 0.25))
    if stage not in range(1, 5) or not np.isfinite([*goal, stop_distance]).all() or stop_distance <= 0:
        raise ValueError("Revisa stage, goal_x, goal_y y stop_distance")
    default = Path(__file__).resolve().parents[1] / "save_model" / f"stage_{stage}_latest.h5"
    path = Path(param("~model", str(default))).expanduser()
    model = load_model(str(path), compile=False)
    if model.input_shape != (None, 28) or model.output_shape != (None, 5):
        raise ValueError("Se espera un DQN de 28 entradas y 5 acciones")

    drive = param("~drive", False) is True
    pub = rospy.Publisher("cmd_vel", Twist, queue_size=1) if drive else None

    rospy.on_shutdown(partial(stop, pub))
    latest = {}
    rospy.Subscriber("odom", Odometry, partial(store_message, latest, "odom"), queue_size=1)
    rospy.Subscriber("scan", LaserScan, partial(store_message, latest, "scan"), queue_size=1)
    rospy.loginfo("Modelo %s | Movimiento habilitado: %s", path, drive)

    previous = None
    try:
        for _ in range(600):
            if rospy.is_shutdown():
                break
            odom, scan = latest.get("odom"), latest.get("scan")
            if not fresh(odom, scan):
                stop(pub)
                rospy.logwarn_throttle(2, "Esperando odom y scan recientes")
            elif scan is not previous:
                previous = scan
                p = odom.pose.pose
                q = p.orientation
                yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
                pose = (p.position.x, p.position.y, yaw)
                try:
                    state, distance = observation(scan, pose, goal, stage, stop_distance)
                except ValueError as error:
                    rospy.logwarn("Prueba detenida: %s", error)
                    break
                if distance < 0.2:
                    rospy.loginfo("Objetivo alcanzado")
                    break
                values = np.asarray(model(state[None, :], training=False))[0]
                if not np.isfinite(values).all():
                    raise ValueError("Predicción no válida")
                action = int(values.argmax())
                rospy.loginfo("Distancia %.2f m | Acción %d", distance, action)
                if rospy.is_shutdown() or not fresh(odom, scan):
                    stop(pub)
                elif drive:
                    cmd = Twist()
                    cmd.linear.x = 0.15
                    cmd.angular.z = (2 - action) * 0.75
                    pub.publish(cmd)
            time.sleep(0.1)
    finally:
        stop(pub)


if __name__ == "__main__":
    main()
