"""Tests for cell occupancy after loading a RailEnv snapshot."""
from pathlib import Path

import numpy as np

from flatland.env_generation.env_generator import env_generator
from flatland.envs.observations import FullEnvObservation
from flatland.envs.persistence import RailEnvPersister
from flatland.envs.rail_env_action import RailEnvActions
from flatland.envs.step_utils.states import TrainState


def test_load_preserves_stopped_agent_occupancy(tmp_path: Path) -> None:
    """A stopped train stays visible at its occupied cell after a snapshot round trip.

    - Setup: Train 0 enters the grid at unit speed and stops at its first cell.
      Train 1 remains off the grid.
    - Load the snapshot. The occupancy grid still contains train 0 at that cell.
    - Keep train 0 stopped. Its position, state, and occupancy entry stay the same.
    """
    env, _, _ = env_generator(
        n_agents=2,
        seed=42,
        speed_ratios={1.0: 1.0},
        malfunction_interval=0,
        obs_builder_object=FullEnvObservation(),
    )
    agent = env.agents[0]
    for _ in range(agent.earliest_departure + 2):
        if agent.current_entry_point is not None:
            break
        env.step({0: RailEnvActions.MOVE_FORWARD})
    env.step({0: RailEnvActions.STOP_MOVING})
    assert agent.state == TrainState.STOPPED
    stopped_at = agent.current_entry_point[0]
    assert env.agent_positions[stopped_at] == agent.handle
    assert env.agents[1].current_entry_point is None

    snapshot = tmp_path / "stopped.pkl"
    RailEnvPersister.save(env, snapshot)
    restored, _ = RailEnvPersister.load_new(snapshot)
    np.testing.assert_array_equal(restored.agent_positions, env.agent_positions)
    restored.step({0: RailEnvActions.STOP_MOVING})
    assert restored.agents[0].state == TrainState.STOPPED
    assert restored.agents[0].current_entry_point[0] == stopped_at
    assert restored.agent_positions[stopped_at] == agent.handle
