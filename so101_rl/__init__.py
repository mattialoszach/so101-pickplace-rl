from gymnasium.envs.registration import register

register(id="SO101PickPlace-v0", entry_point="so101_rl.env:PickPlaceEnv")
