"""The goal reward of the dynamic3d tasks, on the CPU and in the GPU batch."""

# pylint: disable=protected-access

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import kinder
from kinder.envs.dynamic3d.envs import ObjectCentricTidyBot3DEnv
from kinder.envs.dynamic3d.objects.base import Region
from kinder.envs.dynamic3d.tidybot_rewards import (
    GOAL_REWARD_DESCRIPTION,
    GOAL_REWARD_INSIDE,
    GOAL_REWARD_NEAR_DISTANCE,
    GOAL_REWARD_NEAR_MAX,
    goal_predicate_reward,
)

_TASK = (
    Path(kinder.__path__[0]) / "envs/dynamic3d/tasks/ScoopPour3D/ScoopPour3D-o10.json"
)


def test_goal_predicate_reward() -> None:
    """Inside gives the full reward; outside decreases to 0 at the near distance."""
    assert goal_predicate_reward(True, 0.0) == GOAL_REWARD_INSIDE
    assert goal_predicate_reward(True, None) == GOAL_REWARD_INSIDE
    assert goal_predicate_reward(False, None) == 0.0
    assert goal_predicate_reward(False, 0.0) == GOAL_REWARD_NEAR_MAX
    half = goal_predicate_reward(False, GOAL_REWARD_NEAR_DISTANCE / 2)
    assert half == pytest.approx(GOAL_REWARD_NEAR_MAX / 2)
    assert goal_predicate_reward(False, GOAL_REWARD_NEAR_DISTANCE + 1e-6) == 0.0


def test_region_distance_to_point() -> None:
    """The distance is 0 inside the box and Euclidean outside it."""
    site = ET.Element("site", {"name": "r", "pos": "0 0 0", "size": "0.1 0.2 0.3"})
    region = Region("r", site_element=site, parent_pos=np.array([1.0, 0.0, 0.0]))
    assert region.distance_to_point(np.array([1.0, 0.1, 0.2])) == 0.0
    assert region.distance_to_point(np.array([1.15, 0.0, 0.0])) == pytest.approx(0.05)
    assert region.distance_to_point(np.array([1.13, 0.24, 0.0])) == pytest.approx(0.05)


def test_reward_description_is_shared() -> None:
    """All dynamic3d robots describe the same reward."""
    assert "-1.0" in GOAL_REWARD_DESCRIPTION
    assert "-0.01" not in GOAL_REWARD_DESCRIPTION
    assert "5cm" not in GOAL_REWARD_DESCRIPTION


def _cube_into_bin(state, cube_name: str, dx: float = 0.0) -> None:
    """Put a cube at rest 4 cm above the floor of the green bin, moved by dx."""
    target = state.get_object_from_name("bin_green_0")
    cube = state.get_object_from_name(cube_name)
    for axis, offset in zip("xyz", [dx, 0.0, 0.04]):
        state.set(cube, axis, state.get(target, axis) + offset)
    for axis in ["vx", "vy", "vz", "wx", "wy", "wz"]:
        state.set(cube, axis, 0)


def test_cpu_goal_reward_scoop_pour() -> None:
    """The step reward is -1 at the start and grows as cubes reach the bin."""
    env = ObjectCentricTidyBot3DEnv(
        num_objects=10,
        task_config_path=str(_TASK),
        scene_bg=False,
        allow_state_access=True,
    )
    try:
        env.reset(seed=0)
        assert env.goal_reward() == 0.0
        _, reward, _, _, _ = env.step(np.zeros(11, dtype=np.float32))
        assert reward == -1.0

        state = env._get_current_state()
        _cube_into_bin(state, "cube_0")
        env.set_state(state)
        assert env.goal_reward() == pytest.approx(GOAL_REWARD_INSIDE)

        # The box of the target region ends near the walls of the bin. A cube far
        # outside the bin gives nothing; a cube just outside the box gives a part.
        state = env._get_current_state()
        _cube_into_bin(state, "cube_1", dx=0.5)
        env.set_state(state)
        assert env.goal_reward() == pytest.approx(GOAL_REWARD_INSIDE)
        _, results = env._evaluate_goal_predicates()
        holds, distance = results[1]
        assert not holds and distance is not None and distance > 0.3
    finally:
        env.close()


def _has_cuda_warp() -> bool:
    if importlib.util.find_spec("mujoco_warp") is None:
        return False
    try:
        import warp as wp  # pylint: disable=import-outside-toplevel

        return bool(wp.is_cuda_available())
    except Exception:  # pylint: disable=broad-exception-caught
        return False


@pytest.mark.skipif(not _has_cuda_warp(), reason="needs MuJoCo Warp and a CUDA GPU")
def test_batch_goal_reward_matches_cpu() -> None:
    """The goal kernel gives the goal reward of the CPU environment."""
    # pylint: disable=import-outside-toplevel
    import mujoco_warp as mjw

    from kinder.envs.dynamic3d.tidybot_batch_env import TidyBot3DBatchEnv

    batch = TidyBot3DBatchEnv(str(_TASK), num_worlds=3, seed=0)
    try:
        batch.reset()
        env = batch._object_centric_env
        model = batch._mj_model
        bin_adr = int(
            model.joint(env._objects_dict["bin_green_0"].joint_name).qposadr[0]
        )
        qpos = batch._data.qpos.numpy()
        # World 0: no change. World 1: cube_0 inside the green bin. World 2: cube_0
        # inside, and cube_1 at several distances along x from the bin centre.
        for world, cubes in [(1, {"cube_0": 0.0}), (2, {"cube_0": 0.0, "cube_1": 0.0})]:
            for name, dx in cubes.items():
                adr = int(model.joint(env._objects_dict[name].joint_name).qposadr[0])
                qpos[world, adr : adr + 3] = qpos[world, bin_adr : bin_adr + 3]
                qpos[world, adr] += dx
                qpos[world, adr + 2] += 0.04
        expected_values = []
        # The target region is about 0.39 m long in x around the bin centre, so
        # 0.22 m and 0.25 m are in the shaped band outside it.
        for dx in [0.0, 0.22, 0.25, 0.6]:
            qpos_try = qpos.copy()
            adr1 = int(model.joint(env._objects_dict["cube_1"].joint_name).qposadr[0])
            qpos_try[2, adr1] = qpos[2, bin_adr] + dx
            batch._data.qpos.assign(qpos_try)
            mjw.forward(batch._model, batch._data)
            batch._update_observation()
            batch._update_success()
            gpu = batch._goal_reward.numpy()  # type: ignore[no-untyped-call]
            obs = batch._obs.numpy()  # type: ignore[no-untyped-call]
            cpu = []
            for world in range(3):
                batch._single_env.set_state(obs[world])
                cpu.append(env.goal_reward())
            np.testing.assert_allclose(gpu, cpu, atol=2e-3)
            expected_values.append(gpu[2])
        assert gpu[0] == 0.0
        assert gpu[1] == pytest.approx(GOAL_REWARD_INSIDE)
        # cube_1: inside, two distances in the shaped band (decreasing), then far.
        part = [v - GOAL_REWARD_INSIDE for v in expected_values]
        assert part[0] == pytest.approx(GOAL_REWARD_INSIDE)
        assert GOAL_REWARD_NEAR_MAX > part[1] > part[2] > 0.0
        assert part[3] == 0.0
    finally:
        batch.close()
