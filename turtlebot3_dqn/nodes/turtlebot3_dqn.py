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

import json
import hashlib
import os
import pickle
import random
import shutil
import tempfile
import sys
import time
from collections import deque
from importlib import import_module
from pathlib import Path

import numpy as np
import rospy
from keras.models import Sequential, load_model
from keras.optimizers import RMSprop
from keras.layers import Dense, Dropout, Activation
from std_msgs.msg import Float32MultiArray

sys.path.append(str(Path(__file__).resolve().parent.parent))
EPISODES = 3000
SAVE_EVERY = 10


class ReinforceAgent:
    def __init__(self, state_size, action_size, stage='1'):
        self.state_size = state_size
        self.action_size = action_size
        self.stage = str(stage)
        self.episode_step = 6000
        self.target_update = 2000
        self.discount_factor = 0.99
        self.learning_rate = 0.00025
        self.epsilon = 1.0
        self.epsilon_decay = 0.99
        self.epsilon_min = 0.05
        self.batch_size = 64
        self.train_start = 64
        self.memory = deque(maxlen=400000)
        self.global_step = 0
        self.load_episode = 0
        self.save_dir = Path(__file__).resolve().parent.parent / 'save_model'
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = 'stage_' + self.stage + '_'
        self.model = self.buildModel()
        self.target_model = self.buildModel()
        self.restore_checkpoint()

    def buildModel(self):
        model = Sequential([
            Dense(64, input_shape=(self.state_size,), kernel_initializer='lecun_uniform'),
            Activation('relu'),
            Dense(64, kernel_initializer='lecun_uniform'),
            Activation('relu'),
            Dropout(0.2),
            Dense(self.action_size, kernel_initializer='lecun_uniform'),
        ])
        model.compile(loss='mse', optimizer=RMSprop(lr=self.learning_rate, rho=0.9, epsilon=1e-06))
        model.summary()
        return model

    def getQvalue(self, reward, next_target, done):
        return reward if done else reward + self.discount_factor * np.amax(next_target)

    def updateTargetModel(self):
        self.target_model.set_weights(self.model.get_weights())

    def getAction(self, state):
        if np.random.rand() <= self.epsilon:
            self.q_value = np.zeros(self.action_size)
            return random.randrange(self.action_size)
        self.q_value = self.model(np.asarray(state, dtype=np.float32).reshape(1, -1), training=False).numpy()
        return int(np.argmax(self.q_value[0]))

    def appendMemory(self, state, action, reward, next_state, done):
        self.memory.append((np.array(state, dtype=np.float32, copy=True), int(action),
                            float(reward), np.array(next_state, dtype=np.float32, copy=True), bool(done)))

    def trainModel(self):
        if len(self.memory) < max(self.batch_size, self.train_start):
            return
        mini_batch = random.sample(self.memory, self.batch_size)
        states_batch = np.asarray([sample[0] for sample in mini_batch], dtype=np.float32)
        next_states_batch = np.asarray([sample[3] for sample in mini_batch], dtype=np.float32)
        q_values = self.model(states_batch, training=False).numpy()
        next_targets = self.target_model(next_states_batch, training=False).numpy()
        X_batch, Y_batch = [], []
        for i, (states, actions, rewards, next_states, dones) in enumerate(mini_batch):
            q_value = q_values[i:i+1]
            self.q_value = q_value
            next_q_value = self.getQvalue(rewards, next_targets[i:i+1], dones)
            Y_sample = q_value.copy()
            Y_sample[0][actions] = next_q_value
            X_batch.append(states.copy())
            Y_batch.append(Y_sample[0])
            # Preserve the terminal-state augmentation in the original implementation.
            if dones:
                X_batch.append(next_states.copy())
                Y_batch.append([rewards] * self.action_size)
        X_batch = np.asarray(X_batch, dtype=np.float32)
        Y_batch = np.asarray(Y_batch, dtype=np.float32)
        indices = np.random.permutation(len(X_batch))
        for start in range(0, len(indices), self.batch_size):
            idx = indices[start:start + self.batch_size]
            self.model.train_on_batch(X_batch[idx], Y_batch[idx])

    def _load_online(self, path):
        model = load_model(str(path), compile=True)
        if model.input_shape[-1] != self.state_size or model.output_shape[-1] != self.action_size:
            raise ValueError('Checkpoint architecture does not match the agent')
        if model.optimizer is None:
            raise ValueError('Checkpoint has no optimizer')
        self.model = model

    def checkpoint_paths(self):
        return {key: self.save_dir / (self.prefix + name) for key, name in (
            ('model', 'latest.h5'), ('target', 'latest_target.h5'),
            ('state', 'latest.json'), ('replay', 'latest.pkl'))}

    def restore_checkpoint(self):
        paths = self.checkpoint_paths()
        if not paths['model'].is_file():
            if any(p.exists() or p.is_symlink() for p in paths.values()):
                raise ValueError('Incomplete checkpoint: missing online model')
            self.updateTargetModel()
            rospy.loginfo('No checkpoint found; starting with randomly initialized model')
            return
        with paths['state'].open() as f:
            meta = json.load(f)
        # Import an older generation-based checkpoint, if present. All new saves
        # use ordinary files; no symbolic links are created by this version.
        old_current = self.save_dir / (self.prefix + 'current')
        old_generation = paths['model'].is_symlink() and old_current.is_dir()
        if old_generation:
            directory = old_current.resolve(strict=True)
            paths = {'model': directory / 'model.h5', 'target': directory / 'target.h5',
                     'state': directory / 'state.json', 'replay': directory / 'replay.pkl'}
            with paths['state'].open() as f:
                meta = json.load(f)
        full = meta.get('checkpoint_format') == 2 or old_generation
        if full and not old_generation:
            for key in ('model', 'target', 'replay'):
                if file_hash(paths[key]) != meta['sha256'][key]:
                    raise ValueError('Checkpoint files do not match: ' + key)
        elif not full and (paths['target'].exists() or paths['replay'].exists()):
            raise ValueError('Unrecognized or incomplete checkpoint; check the four files')
        self._load_online(paths['model'])
        self.epsilon = float(meta['epsilon'])
        self.load_episode = int(meta['episode'])
        self.global_step = int(meta.get('global_step', 0))
        if full:
            self.target_model.load_weights(str(paths['target']))
            # Only unpickle trusted files created by this project.
            with paths['replay'].open('rb') as f:
                payload = pickle.load(f)
            if old_generation:
                replay = payload
                with (directory / 'python_rng.pkl').open('rb') as f:
                    python_rng = pickle.load(f)
                with (directory / 'numpy_rng.pkl').open('rb') as f:
                    numpy_rng = pickle.load(f)
            else:
                replay = payload['memory']
                python_rng = payload['python_rng']
                numpy_rng = payload['numpy_rng']
            if not isinstance(replay, (deque, list)) or len(replay) != meta['memory_size']:
                raise ValueError('Invalid replay buffer or size mismatch')
            if len(replay) > self.memory.maxlen:
                raise ValueError('Replay buffer exceeds configured capacity')
            self.memory = deque(replay, maxlen=self.memory.maxlen)
            if int(self.model.optimizer.iterations.numpy()) != meta['optimizer_iterations']:
                raise ValueError('Optimizer iterations were not restored correctly')
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        else:
            self.updateTargetModel()
            rospy.logwarn('Legacy model restored; target synchronized and replay starts empty')
        rospy.loginfo('Checkpoint restored: episode=%d, step=%d, memory=%d, epsilon=%.5f',
                      self.load_episode, self.global_step, len(self.memory), self.epsilon)

    def save_checkpoint(self, episode):
        paths = self.checkpoint_paths()
        meta = {'checkpoint_format': 2, 'episode': int(episode), 'epsilon': float(self.epsilon),
                'global_step': int(self.global_step), 'memory_size': len(self.memory),
                'optimizer_iterations': int(self.model.optimizer.iterations.numpy())}
        # Stage all four files on the same filesystem before replacing latest.
        # JSON is published last; hashes detect interrupted/mixed checkpoints.
        with tempfile.TemporaryDirectory(prefix='.dqn-save-', dir=str(self.save_dir)) as directory:
            temp = {key: Path(directory) / path.name for key, path in paths.items()}
            self.model.save(str(temp['model']), include_optimizer=True)
            self.target_model.save_weights(str(temp['target']))
            with temp['replay'].open('wb') as f:
                pickle.dump({'memory': self.memory, 'python_rng': random.getstate(),
                             'numpy_rng': np.random.get_state()}, f, protocol=pickle.HIGHEST_PROTOCOL)
            meta['sha256'] = {key: file_hash(temp[key]) for key in ('model', 'target', 'replay')}
            with temp['state'].open('w') as f:
                json.dump(meta, f, indent=2)
            # Preserve the existing numbered model and metadata snapshots.
            if episode % SAVE_EVERY == 0:
                for key, suffix in (('model', 'h5'), ('state', 'json')):
                    destination = self.save_dir / (self.prefix + str(episode) + '.' + suffix)
                    snapshot = Path(directory) / destination.name
                    shutil.copy2(temp[key], snapshot)
                    os.replace(str(snapshot), str(destination))
            for key in ('model', 'target', 'replay', 'state'):
                os.replace(str(temp[key]), str(paths[key]))
        rospy.loginfo('MODEL SAVED: episode=%d, step=%d, memory=%d', episode, self.global_step, len(self.memory))


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    rospy.init_node('turtlebot3_dqn')
    stage = str(rospy.get_param('/turtlebot3_dqn/stage'))
    Env = import_module('src.turtlebot3_dqn.environment_stage_' + stage)
    pub_result = rospy.Publisher('result', Float32MultiArray, queue_size=5)
    pub_get_action = rospy.Publisher('get_action', Float32MultiArray, queue_size=5)
    result = Float32MultiArray()
    get_action = Float32MultiArray()
    env = Env.Env(5)
    agent = ReinforceAgent(28, 5, stage)
    start_time = time.time()
    last_completed = agent.load_episode
    for episode_number in range(agent.load_episode + 1, EPISODES + 1):
        if rospy.is_shutdown():
            break
        state = env.reset()
        score = 0.0
        for episode_step in range(agent.episode_step):
            if rospy.is_shutdown():
                return
            action = agent.getAction(state)
            next_state, reward, done = env.step(action)
            # Preserve original timeout semantics: a time limit ends the episode,
            # but does not turn a nonterminal transition into a terminal target.
            agent.appendMemory(state, action, reward, next_state, done)
            agent.trainModel()
            agent.global_step += 1
            if agent.global_step % agent.target_update == 0:
                agent.updateTargetModel()
                rospy.loginfo('UPDATE TARGET NETWORK: step=%d', agent.global_step)
            score += reward
            state = next_state
            get_action.data = [action, score, reward]
            pub_get_action.publish(get_action)
            if episode_step >= 500:
                rospy.loginfo('Time out!!')
                done = True
            if done:
                result.data = [score, float(np.max(agent.q_value))]
                pub_result.publish(result)
                m, s = divmod(int(time.time() - start_time), 60)
                h, m = divmod(m, 60)
                rospy.loginfo('Ep: %d score: %.2f memory: %d epsilon: %.2f time: %d:%02d:%02d', episode_number, score, len(agent.memory), agent.epsilon, h, m, s)
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
                last_completed = episode_number
                if episode_number % SAVE_EVERY == 0:
                    agent.save_checkpoint(episode_number)
                break
    if not rospy.is_shutdown() and last_completed > agent.load_episode and last_completed % SAVE_EVERY != 0:
        agent.save_checkpoint(last_completed)


if __name__ == '__main__':
    main()
