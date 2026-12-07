
#!/usr/bin/env python
#################################################################################
# Copyright 2026 University of Castilla-La Mancha
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#################################################################################

# Authors: Noelia Vallez #

import rospy
import os
import sys
import time
import numpy as np

from keras.models import load_model
from importlib import import_module
from std_msgs.msg import Float32MultiArray

sys.path.append(
    os.path.dirname(os.path.abspath(os.path.dirname(__file__)))
)

TEST_EPISODES = 100
MAX_STEPS = 501


class TestAgent:

    def __init__(self, stage):

        package_path = os.path.dirname(
            os.path.dirname(os.path.realpath(__file__))
        )

        model_path = os.path.join(
            package_path,
            "save_model",
            "stage_" + stage + "_latest.h5"
        )

        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)

        self.model = load_model(
            model_path,
            compile=False
        )

        rospy.loginfo("Model loaded: %s", model_path)

    def getAction(self, state):

        state = np.asarray(
            state, dtype=np.float32
        ).reshape(1, -1)

        q_values = self.model(
            state, training=False
        ).numpy()[0]

        return int(np.argmax(q_values)), q_values


if __name__ == "__main__":

    rospy.init_node("turtlebot3_dqn_test")

    stage = str(rospy.get_param("~stage", "1"))

    test_episodes = int(
        rospy.get_param("~episodes", TEST_EPISODES)
    )

    Env = import_module(
        "src.turtlebot3_dqn.environment_stage_" + stage
    )

    action_size = 5

    env = Env.Env(action_size)
    agent = TestAgent(stage)

    pub_result = rospy.Publisher(
        "result", Float32MultiArray, queue_size=5
    )

    pub_get_action = rospy.Publisher(
        "get_action", Float32MultiArray, queue_size=5
    )

    scores = []
    steps = []
    start_time = time.time()

    for episode in range(1, test_episodes + 1):

        if rospy.is_shutdown():
            break

        state = env.reset()
        score = 0.0
        episode_start = time.time()
        episode_steps = 0

        for step in range(MAX_STEPS):

            if rospy.is_shutdown():
                break

            action, q_values = agent.getAction(state)

            next_state, reward, done = env.step(action)

            score += reward
            state = next_state
            episode_steps = step + 1

            get_action = Float32MultiArray()
            get_action.data = [action, score, reward]
            pub_get_action.publish(get_action)

            if done or episode_steps >= MAX_STEPS:
                break

        if rospy.is_shutdown():
            break

        elapsed = time.time() - episode_start

        scores.append(score)
        steps.append(episode_steps)

        result = Float32MultiArray()
        result.data = [score, float(np.max(q_values))]
        pub_result.publish(result)

        rospy.loginfo(
            "TEST Ep: %d | Score: %.2f | "
            "Steps: %d | Time: %.2f s",
            episode, score, episode_steps, elapsed
        )

    if scores:
        print("\n========== TEST RESULTS ==========")
        print("Stage:", stage)
        print("Episodes:", len(scores))
        print("Mean reward:", np.mean(scores))
        print("Std reward:", np.std(scores))
        print("Maximum reward:", np.max(scores))
        print("Minimum reward:", np.min(scores))
        print("Mean steps:", np.mean(steps))
        print("Total time:", time.time() - start_time)
        print("==================================")

