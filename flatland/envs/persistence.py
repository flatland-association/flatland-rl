import io
import pickle
from fractions import Fraction
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Union, Any

import msgpack
import msgpack_numpy
import numpy as np

from flatland.core.effects_generator import EffectsGenerator, find_effects_generator, make_multi_effects_generator
from flatland.core.grid.grid_resource_map import GridResourceMap
from flatland.envs.rail_trainrun_data_structures import Waypoint
from flatland.envs.record_steps_effects_generator import RecordStepsEffectsGenerator

msgpack_numpy.patch()
from flatland.envs.rail_grid_transition_map import RailGridTransitionMap
from flatland.envs import rail_env
from flatland.envs.step_utils import env_utils
from flatland.utils.seeding import random_state_to_hashablestate
from flatland.core.env_observation_builder import DummyObservationBuilder, ObservationBuilder
from flatland.envs.agent_utils import Agent, EnvAgent, load_env_agent

# cannot import objects / classes directly because of circular import
from flatland.envs import malfunction_generators as mal_gen
from flatland.envs import rail_generators as rail_gen
from flatland.envs import line_generators as line_gen
from flatland.envs import timetable_generators as tt_gen
from flatland.envs import malfunction_effects_generators as mal_eff_gen


class _LegacyActionSaver:
    """
    Stand-in for `flatland.envs.step_utils.action_saver.ActionSaver`, removed from the live codebase.
    Every persisted `Agent.action_saver` slot up to that point pickled a real `ActionSaver` instance by
    class reference - without this stand-in, `_LegacyCompatUnpickler` would still resolve, but a plain
    `pickle.load`/`pickle.loads` on such a file fails outright with `ModuleNotFoundError` before
    `load_env_agent` ever gets a chance to discard the (already-unused) value.
    """


class _LegacyCompatUnpickler(pickle.Unpickler):
    _LEGACY_STUBS = {
        ("flatland.envs.step_utils.action_saver", "ActionSaver"): _LegacyActionSaver,
    }

    def find_class(self, module, name):
        stub = self._LEGACY_STUBS.get((module, name))
        if stub is not None:
            return stub
        return super().find_class(module, name)


def _to_tuple(x: Any) -> Any:
    """Recursively convert (msgpack-deserialized) lists back to tuples."""
    if isinstance(x, (list, tuple)):
        return tuple(_to_tuple(e) for e in x)
    return x


def edge_lengths_to_env_dict(edge_lengths: Dict) -> List[Tuple]:
    """
    The rail's edge lengths as persisted by `RailEnvPersister.get_full_state`: a list of `(u, v, numerator,
    denominator)` tuples. msgpack cannot persist tuple keys, nor `Fraction`s, so each length is split into two ints
    (an `int` length has denominator 1). See `edge_lengths_from_env_dict()` for the way back.
    """
    return [(u, v, length.numerator, length.denominator) for (u, v), length in edge_lengths.items()]


def edge_lengths_from_env_dict(env_dict: Dict) -> Optional[Dict]:
    """
    The rail's edge lengths as persisted by `RailEnvPersister.get_full_state` (see `edge_lengths_to_env_dict()`) back
    to a dict keyed by `(u, v)`. msgpack round-trips tuples as lists, so the `((r, c), d)` entry point tuples are
    restored. A length with denominator 1 comes back as `int`, any other as `Fraction`. None if not persisted.
    """
    entries = env_dict.get("edge_lengths", None)
    if not entries:
        return None
    return {(_to_tuple(u), _to_tuple(v)): numerator if denominator == 1 else Fraction(numerator, denominator)
            for u, v, numerator, denominator in entries}


def _serialize_agent(agent: EnvAgent) -> Agent:
    """
    `EnvAgent.to_agent()` puts a raw `set` in `targets`, which is unhashable to any `flatland-rl` older than
    the `Agent.target` -> `Agent.targets` rename (that old code still expects a bare `(row, col)` position in
    that slot and does `{(agent_tuple.target, d) for d in Grid4TransitionsEnum}` on it unconditionally). A
    tuple is equally lossless but hashable everywhere.
    """
    agent_tuple = agent.to_agent()
    return agent_tuple._replace(targets=tuple(sorted(agent_tuple.targets)))


def _deserialize_agent_tuple(agent_tuple: Agent) -> Agent:
    """
    Undo `_serialize_agent`'s tuple encoding before handing off to `load_env_agent`, which otherwise only
    recognizes a `set`/`frozenset` of entry points (or, for legacy pre-`targets` pickles, a bare
    `(row, col)` position - left untouched here). Discriminate structurally rather than by scalar type, since
    legacy pickles hold `numpy.int32` row/col values, not plain `int`s: a bare position's first element is a
    scalar, whereas a tuple of `(position, direction)` pairs has a `tuple` as its first element.
    """
    targets = agent_tuple.targets
    is_legacy_bare_position = isinstance(targets, tuple) and len(targets) == 2 and not isinstance(targets[0], tuple)
    if isinstance(targets, (tuple, list)) and not is_legacy_bare_position:
        agent_tuple = agent_tuple._replace(targets=set(targets))
    return agent_tuple


class RailEnvPersister(object):

    @classmethod
    def save(cls, env, filename: Union[str, Path], save_distance_maps=False):
        """
        Saves environment and distance map information in a file

        Parameters:
        ---------
        filename: string
        save_distance_maps: bool
        """

        env_dict = cls.get_full_state(env)

        if isinstance(filename, Path):
            filename = str(filename)

        if save_distance_maps is True:
            oDistMap = env.distance_map.get()
            if oDistMap is not None:
                if len(oDistMap) > 0:
                    env_dict["distance_map"] = oDistMap
                else:
                    print("[WARNING] Unable to save the distance map for this environment, as none was found !")
            else:
                print("[WARNING] Unable to save the distance map for this environment, as none was found !")

        with open(filename, "wb") as file_out:

            if filename.endswith("mpk"):
                data = msgpack.packb(env_dict)


            elif filename.endswith("pkl"):
                data = pickle.dumps(env_dict)
                # pickle.dump(env_dict, file_out)

            file_out.write(data)

    @classmethod
    def save_episode(cls, env, filename):
        dict_env = cls.get_full_state(env)

        # Add additional info to dict_env before saving
        dict_env["episode"] = env.cur_episode
        record_steps_effects_generator = find_effects_generator(env.effects_generator, RecordStepsEffectsGenerator)
        dict_env["actions"] = record_steps_effects_generator.list_actions if record_steps_effects_generator is not None else []
        dict_env["shape"] = (env.width, env.height)
        dict_env["max_episode_steps"] = env._max_episode_steps

        with open(filename, "wb") as file_out:
            if filename.endswith(".mpk"):
                file_out.write(msgpack.packb(dict_env))
            elif filename.endswith(".pkl"):
                pickle.dump(dict_env, file_out)

    @classmethod
    def load(cls, env: "RailEnv",
             filename: Union[str, Path] = None,
             env_dict=None,
             load_from_package: Optional[str] = None,
             obs_builder: Optional[ObservationBuilder["RailEnv", "RailEnv"]] = None):
        """
        Load environment with distance map from a file into existing env.

        Parameters:
        -------
        env: RailEnv
        filename: Union[str, Path]
        load_from_package: Optional[str]
            defaults to `None`.
        obs_builder : ObservationBuilder[RailEnv]
            defaults to `None`. If `None`, then a `DummyObservationBuilder` is installed.
        """
        if env_dict is None:
            env_dict = cls.load_env_dict(filename, load_from_package=load_from_package)
        cls.set_full_state(env, env_dict)

        if obs_builder is None:
            obs_builder = DummyObservationBuilder()
        env.obs_builder = obs_builder
        env.obs_builder.reset(env)

    @classmethod
    def load_new(cls,
                 filename: Union[str, Path],
                 load_from_package=None,
                 obs_builder: Optional[ObservationBuilder[Any, "RailEnv"]] = None,
                 rewards: Optional["Rewards"] = None,
                 effects_generator: Optional[EffectsGenerator["RailEnv"]] = None,
                 skip_state_machine_update: Optional[bool] = None,
                 ) -> Tuple["RailEnv", Dict]:
        """
        Load environment with distance map from a file into new env.

        `obs_builder`, `rewards` and `effects_generator` are never part of the persisted state as such (only
        `effects_generator` has a persisted counterpart, restored from `env_dict`); if given, each of
        the three always takes effect for the restored env, replacing rather than merging with any restored
        or default counterpart.

        Parameters:
        -------
        filename: Union[str, Path]
        load_from_package: Optional[str]
            defaults to `None`.
        obs_builder : ObservationBuilder[RailEnv]
            obs builder for the restored env. Defaults to `DummyObservationBuilder` if not given.
        rewards : Rewards
            rewards for the restored env. Defaults to the env's own default rewards if not given.
        effects_generator : EffectsGenerator
            if given, replaces the effects generator restored from `env_dict` instead of being discarded.
        skip_state_machine_update : Optional[bool]
            Defaults to the setting saved with the env (`get_full_state()`), else (files saved before it was
            saved) `True`: the returned env's `agent.state`/`agent.state_machine` are never updated by
            `step()` (see `RailEnvStateMachineWrapper`) - `step()`'s own position/speed/reward/done control
            flow, and `get_info_dict()`'s `state`/`action_required` fields, are unaffected either way (both
            derived via `EnvAgent.derived_state()`). Pass `False` only if a caller needs `agent.state`/
            `agent.state_machine` themselves (real state-machine semantics). A file saved mid-episode without
            state machine updates then gets its state machines started from `EnvAgent.derived_state()`.
        """

        env_dict = cls.load_env_dict(filename, load_from_package=load_from_package)
        if skip_state_machine_update is None:
            # files saved before the setting was persisted: not updated, as before
            skip_state_machine_update = env_dict.get("skip_state_machine_update", True)

        llGrid = env_dict["grid"]
        height = len(llGrid)
        width = len(llGrid[0])

        # local import: avoids a circular import (persistence <- timetable_generators <- rail_env, all
        # loaded as a side effect of rail_env.py's own top-level `import timetable_generators`, before
        # AbstractRailEnv is defined in this same rail_env module).
        from flatland.envs.rail_env_state_machine_wrapper import RailEnvStateMachineWrapper

        if obs_builder is None:
            obs_builder = DummyObservationBuilder()
        env = rail_env.RailEnv(
            width=width, height=height,
            rail_generator=rail_gen.rail_from_file(env_dict=env_dict),
            line_generator=line_gen.line_from_file(env_dict=env_dict),
            timetable_generator=tt_gen.timetable_from_file(env_dict=env_dict),
            malfunction_generator=mal_gen.FileMalfunctionGen(env_dict=env_dict),
            obs_builder_object=obs_builder,
            record_steps=True,
            rewards=rewards,
        )
        if not skip_state_machine_update:
            env = RailEnvStateMachineWrapper(env)
        cls.set_full_state(env, env_dict, effects_generator=effects_generator)
        if not skip_state_machine_update and env._elapsed_steps > 0:
            # A file saved mid-episode without updates (or before the setting was persisted), loaded with updates,
            # has every state machine still at its default (`WAITING`, not live). Start those from the state
            # derived from position, speed and malfunction, so the next `step()` continues from there.
            for agent in env.agents:
                if not agent.state_machine.is_live:
                    agent.state_machine.set_state(agent.derived_state())

        env.obs_builder.reset(env)

        return env, env_dict

    @classmethod
    def load_env_dict(cls, filename: Union[str, Path], load_from_package=None) -> Dict:
        if isinstance(filename, Path):
            filename = str(filename)
        if load_from_package is not None:
            from importlib_resources import read_binary
            load_data = read_binary(load_from_package, filename)
        else:
            with open(filename, "rb") as file_in:
                load_data = file_in.read()

        if filename.endswith("mpk"):
            env_dict = msgpack.unpackb(load_data, use_list=False, raw=False)
        elif filename.endswith("pkl"):
            try:
                env_dict = _LegacyCompatUnpickler(io.BytesIO(load_data)).load()
            except ValueError:
                print("pickle failed to load file:", filename, " trying msgpack (deprecated)...")
                env_dict = msgpack.unpackb(load_data, use_list=False, raw=False)
        else:
            print(f"filename {filename} must end with either pkl or mpk")
            env_dict = {}

        return env_dict

    @classmethod
    def load_resource(cls, package, resource):
        """
        Load environment (with distance map?) from a binary
        """
        return cls.load_new(resource, load_from_package=package)

    @classmethod
    def set_full_state(cls, env, env_dict, effects_generator: Optional[EffectsGenerator] = None):
        """
        Sets environment state from env_dict

        Parameters
        -------
        env_dict: dict
        effects_generator: Optional[EffectsGenerator]
            if given, replaces the effects generator restored from `env_dict` instead of being discarded.
            Without this, any effects generator passed to the `RailEnv` constructor would be silently
            discarded here, since `env_dict`'s "new format" `effects_generator` state (if present) always
            takes precedence at reconstruction time.
        """
        env.rail = RailGridTransitionMap(1, 1)  # dummy
        grid = np.array(env_dict["grid"])

        if "level_free_positions" in env_dict:
            env.resource_map = GridResourceMap(env_dict["level_free_positions"])

        env.height, env.width = grid.shape
        # use new rail object instance for lru cache scoping and garbage collection to work properly
        env.rail = RailGridTransitionMap(height=env.height, width=env.width)
        env.rail.grid = grid
        env.rail.edge_lengths = edge_lengths_from_env_dict(env_dict)

        # Replace the agents tuple with EnvAgent objects. Target entry points are not serialised with rail
        # validity, so `load_env_agent`/`load_legacy_static_agent` filter them against the (now available) rail
        # grid at load time. Otherwise, done in env._agents_from_line() during reset().
        if "agents_static" in env_dict:
            env_dict["agents"] = EnvAgent.load_legacy_static_agent(env_dict["agents_static"], env.rail)
            # remove the legacy key
            del env_dict["agents_static"]
        elif "agents" in env_dict:
            env_dict["agents"] = [load_env_agent(_deserialize_agent_tuple(d), env.rail) for d in env_dict["agents"]]

        # Initialise the env with the frozen agents in the file
        env.agents = env_dict.get("agents", [])

        # For consistency, set number_of_agents, which is the number which will be generated on reset
        env.number_of_agents = env.get_num_agents()

        env.dones = dict.fromkeys(list(range(env.get_num_agents())) + ["__all__"], False)

        max_episode_steps = env_dict.get('max_episode_steps', None)
        if max_episode_steps is not None:
            env._max_episode_steps = max_episode_steps
        _elapsed_steps = env_dict.get("elapsed_steps", None)
        if _elapsed_steps is not None:
            env._elapsed_steps = _elapsed_steps

        env.distance_map.distance_map = env_dict.get('distance_map', None)
        env.distance_map.reset(env.agents, env.rail)
        env.distance_map._compute(env.agents, env.rail)

        random_seed = env.random_seed = env_dict.get("random_seed", None)
        if random_seed is not None:
            env.random_seed = random_seed

        seed_history = env_dict.get("seed_history", None)
        if seed_history is not None:
            env.seed_history = seed_history

        # it's not sufficient to store random_seed, as seeding from random_seed is done
        # at start of reset (before rail/line/timetable (re-)generation,
        # hence np_random depends on rail/line/timetable generation
        np_random_state = env_dict.get("np_random_state", None)
        if np_random_state is not None:
            env.np_random.set_state(np_random_state)
        dev_pred_dict_ = env_dict.get("dev_pred_dict", None)
        if dev_pred_dict_ is not None:
            env.dev_pred_dict = dev_pred_dict_
        dev_obs_dict_ = env_dict.get("dev_obs_dict", None)
        if dev_obs_dict_ is not None:
            env.dev_obs_dict = dev_obs_dict_

        env.temp_transition_data = {i: env_utils.AgentTransitionData(None, None) for i in range(env.get_num_agents())}

        dones = env_dict.get("dones", None)
        if dones is not None:
            env.dones = dones

        env.agent_positions = np.full((env.height, env.width), -1, dtype=int)
        for agent in env.agents:
            if agent.current_entry_point is not None:
                env.agent_positions[agent.current_entry_point[0]] = agent.handle

        # backwards compatibility
        for agent in env.agents:
            agent.waypoints = [[waypoint_alternatives] if isinstance(waypoint_alternatives, Waypoint) else waypoint_alternatives for waypoint_alternatives in
                               agent.waypoints]
        env.rail_generator = rail_gen.rail_from_file(env_dict=env_dict)
        env.line_generator = line_gen.line_from_file(env_dict=env_dict)
        env.timetable_generator = tt_gen.timetable_from_file(env_dict=env_dict)

        if effects_generator is not None:
            env.effects_generator = effects_generator
        else:
            env.effects_generator = cls._apply_effects_generator(env_dict)

        if "stations_links" in env_dict:
            env.stations_links = env_dict["stations_links"]

    @classmethod
    def _apply_effects_generator(cls, env_dict: dict):
        # new format takes precedence: if the full effects_generator state was saved, that alone is authoritative
        effects_generators_specs = env_dict.get("effects_generator", None)
        if effects_generators_specs is not None:
            effects_generator = EffectsGenerator.from_state(effects_generators_specs)
        else:
            effects_generator = cls._patch_malfunction_effects_generator(EffectsGenerator(), env_dict)

        effects_generator = cls._patch_record_steps_effects_generator(effects_generator, env_dict)
        return effects_generator

    @classmethod
    def _patch_malfunction_effects_generator(cls, effects_generator: EffectsGenerator, env_dict: dict) -> EffectsGenerator:
        """
        Backwards compatibility: legacy files (pre-dating the "effects_generator" state key) stored malfunction
        parameters directly under a top-level "malfunction" key - reconstruct a MalfunctionEffectsGenerator from it.
        """
        if env_dict.get('malfunction') is not None and isinstance(env_dict.get('malfunction').malfunction_rate, float) and isinstance(
            env_dict.get('malfunction').min_duration, int) and isinstance(env_dict.get('malfunction').max_duration, int):
            malfunction_generator = mal_gen.ParamMalfunctionGen.extract_malfunction_generator(env_dict)
            return mal_eff_gen.MalfunctionEffectsGenerator(malfunction_generator)
        return effects_generator

    @classmethod
    def _patch_record_steps_effects_generator(cls, effects_generator: EffectsGenerator, env_dict: dict) -> EffectsGenerator:
        # old format: actions recorded by `save_episode` under a dedicated top-level key, not part of `effects_generator`
        # state. Its mere presence is the signal that recording was desired - patch a `RecordStepsEffectsGenerator` in
        # with that history if the "new format" restore above didn't already deserialize one.
        list_actions = env_dict.get("actions", None)
        if list_actions is not None:
            record_steps_effects_generator = find_effects_generator(effects_generator, RecordStepsEffectsGenerator)
            if record_steps_effects_generator is None:
                record_steps_effects_generator = RecordStepsEffectsGenerator()
                effects_generator = make_multi_effects_generator(effects_generator, record_steps_effects_generator)
            record_steps_effects_generator.set_state(list_actions)
        return effects_generator

    @classmethod
    def get_full_state(cls, env):
        """
        Returns state of environment in dict object, ready for serialization

        """
        grid_data = env.rail.grid.tolist()

        # msgpack cannot persist EnvAgent so use the Agent namedtuple.
        agent_data = [_serialize_agent(agent) for agent in env.agents]
        malfunction_data: mal_gen.MalfunctionProcessData = env.malfunction_process_data

        effects_generator = env.effects_generator.__getstate__()

        msg_data_dict = {
            "grid": grid_data,
            "level_free_positions": env.resource_map.level_free_positions,
            "agents": agent_data,
            "malfunction": malfunction_data,
            "malfunction_cached_random_state": env.malfunction_generator._cached_random_state if hasattr(env.malfunction_generator,
                                                                                                         '_cached_random_state') else None,
            "malfunction_rand_idx": env.malfunction_generator._rand_idx if hasattr(env.malfunction_generator, '_rand_idx') else None,
            "max_episode_steps": env._max_episode_steps,
            "elapsed_steps": env._elapsed_steps,
            "random_seed": env.random_seed,
            "seed_history": env.seed_history,
            "np_random_state": random_state_to_hashablestate(env.np_random),
            "dev_pred_dict": env.dev_pred_dict,
            "dev_obs_dict": env.dev_obs_dict,
            "dones": env.dones,
            "effects_generator": effects_generator,
            # wrapping (`RailEnvStateMachineWrapper`) is a property of the env object: save it, so a reload restores it
            "skip_state_machine_update": getattr(env, "skip_state_machine_update", True),
        }
        if hasattr(env, "stations_links"):
            msg_data_dict["stations_links"] = env.stations_links
        if env.rail.edge_lengths:
            msg_data_dict["edge_lengths"] = edge_lengths_to_env_dict(env.rail.edge_lengths)
        return msg_data_dict

    ################################################################################################
    # deprecated methods moved from RailEnv.  Most likely broken.

    def deprecated_get_full_state_msg(self) -> msgpack.Packer:
        """
        Returns state of environment in msgpack object
        """
        msg_data_dict = self.get_full_state_dict()
        return msgpack.packb(msg_data_dict, use_bin_type=True)

    def deprecated_get_agent_state_msg(self) -> msgpack.Packer:
        """
        Returns agents information in msgpack object
        """
        agent_data = [agent.to_agent() for agent in self.agents]
        msg_data = {
            "agents": agent_data}
        return msgpack.packb(msg_data, use_bin_type=True)

    def deprecated_get_full_state_dist_msg(self) -> msgpack.Packer:
        """
        Returns environment information with distance map information as msgpack object
        """
        grid_data = self.rail.grid.tolist()
        agent_data = [agent.to_agent() for agent in self.agents]

        # I think these calls do nothing - they create packed data and it is discarded
        # msgpack.packb(grid_data, use_bin_type=True)
        # msgpack.packb(agent_data, use_bin_type=True)

        distance_map_data = self.distance_map.get()
        malfunction_data: mal_gen.MalfunctionProcessData = self.malfunction_process_data
        # msgpack.packb(distance_map_data, use_bin_type=True)  # does nothing
        msg_data = {
            "grid": grid_data,
            "agents": agent_data,
            "distance_map": distance_map_data,
            "malfunction": malfunction_data}
        return msgpack.packb(msg_data, use_bin_type=True)

    def deprecated_set_full_state_msg(self, msg_data):
        """
        Sets environment state with msgdata object passed as argument

        Parameters
        -------
        msg_data: msgpack object
        """
        data = msgpack.unpackb(msg_data, use_list=False, encoding='utf-8')
        self.rail.grid = np.array(data["grid"])
        # agents are always reset as not moving
        if "agents_static" in data:
            self.agents = EnvAgent.load_legacy_static_agent(data["agents_static"])
        else:
            self.agents = [EnvAgent(*d[0:12]) for d in data["agents"]]
        # setup with loaded data
        self.height, self.width = self.rail.grid.shape
        self.rail.height = self.height
        self.rail.width = self.width
        self.dones = dict.fromkeys(list(range(self.get_num_agents())) + ["__all__"], False)

    def deprecated_set_full_state_dist_msg(self, msg_data):
        """
        Sets environment grid state and distance map with msgdata object passed as argument

        Parameters
        -------
        msg_data: msgpack object
        """
        data = msgpack.unpackb(msg_data, use_list=False, encoding='utf-8')
        self.rail.grid = np.array(data["grid"])
        # agents are always reset as not moving
        if "agents_static" in data:
            self.agents = EnvAgent.load_legacy_static_agent(data["agents_static"])
        else:
            self.agents = [EnvAgent(*d[0:12]) for d in data["agents"]]
        if "distance_map" in data.keys():
            self.distance_map.set(data["distance_map"])
        # setup with loaded data
        self.height, self.width = self.rail.grid.shape
        self.rail.height = self.height
        self.rail.width = self.width
        self.dones = dict.fromkeys(list(range(self.get_num_agents())) + ["__all__"], False)
