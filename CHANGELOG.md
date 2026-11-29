# Changelog

All notable changes to Flatland will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [5.0.0](https://github.com/flatland-association/flatland-rl/compare/v4.3.0...v5.0.0) (2026-11-29)


### ⚠ BREAKING CHANGES

* **rewards:** count every intermediate stop served on time in PunctualityRewards. ([#584](https://github.com/flatland-association/flatland-rl/issues/584))
* **rewards:** punctuality scores fall for agents that pass an intermediate stop within its time window without halting, or stand there only during a malfunction. DefaultRewards and the ECML 2026 rewards no longer give the "intermediate stop not served" penalty to an agent that halts at the stop with speed 0 after DO_NOTHING, e.g. in the step a malfunction at the stop ends.
* **rewards:** punctuality scores rise for agents with two or more intermediate stops served on time. Agents with at most one intermediate stop, late or missed stops, the initial stop and the target count as before.
* D2.2 agents live on "edges" aka. configuration. ([#500](https://github.com/flatland-association/flatland-rl/issues/500))
* D2.3 actions are applied at cell entry (design change). ([#501](https://github.com/flatland-association/flatland-rl/issues/501))
* D2.3b position update post conditions and step() cleanup. ([#502](https://github.com/flatland-association/flatland-rl/issues/502))
* D2.7 let `STOP_MOVING` complete an in-flight cell-boundary crossing. ([#509](https://github.com/flatland-association/flatland-rl/issues/509))
* D4. make malfunction handler consistent with state by decrementing at beginning of step(). ([#510](https://github.com/flatland-association/flatland-rl/issues/510))
* D3 initialize speed/distance to None instead of max speed when off map (changes behaviour upon map entry when not full acceleration delta). ([#511](https://github.com/flatland-association/flatland-rl/issues/511))
* D1* stopped -> moving should never accumulate distance. ([#513](https://github.com/flatland-association/flatland-rl/issues/513))
* D6* cleanup collect and distribute in step(). ([#514](https://github.com/flatland-association/flatland-rl/issues/514))
* D5/6 map entering cleanup (malfunction or no malfunction). ([#515](https://github.com/flatland-association/flatland-rl/issues/515))
* D6* step() cleanup from pre-post. ([#517](https://github.com/flatland-association/flatland-rl/issues/517))
* D6* cleanup candidate definitions. ([#518](https://github.com/flatland-association/flatland-rl/issues/518))
* D2.1 rename configuration to entry points. ([#499](https://github.com/flatland-association/flatland-rl/issues/499))
* **env:** validate acceleration_delta, braking_delta and max speed when the env is built. ([#579](https://github.com/flatland-association/flatland-rl/issues/579))
* **core:** snap float speed deltas to 1/n as max speeds are.
* **speed counter:** make crossed keyword-only in SpeedCounter.set(). ([#575](https://github.com/flatland-association/flatland-rl/issues/575))
* **speed counter:** distance map values, shortest_path_length() and the decision point graph's lengths can be Fractions; with a fractional edge length, the grid distance map is an object array, which numeric array operations need to convert first ([#542](https://github.com/flatland-association/flatland-rl/issues/542)).
* **env:** with remove_agents_at_target=False, the distance of an agent that reached its target is the leftover of the crossing into the target edge (often 0) instead of 1, also with unit edge lengths.
* **malfunctions:** reproduce the malfunctions on a reset with the same seed. ([#566](https://github.com/flatland-association/flatland-rl/issues/566))
* **observations:** from the second episode on, the blind periods come from a new block, and they also start over when the observation builder is reset mid-episode (loading an env, changing a policy runner's policy).
* **malfunctions:** max_num_malfunctions is now a maximum per episode, not per env: an env reset for several episodes can have up to max_num_malfunctions malfunctions in each.
* **malfunctions:** from the second episode of an env on, the malfunctions differ from before. Seeded resets now repeat them; unseeded resets (e.g. RL training's auto-resets) draw a new block per episode, so they get other, still random, malfunctions, and later envs differ too. A reset after loading an env saved mid-episode drops its persisted block. The first episode of a new env is unchanged.
* **env:** agent banked at end of edge and restarting at full speed does loses distance in first step: no distance upon invalid action or forced stop . ([#545](https://github.com/flatland-association/flatland-rl/issues/545))
* rename Configuration/ConfigurationType to EntryPoint across flatland-rl.
* revise action required, acceleration/braking with pre-step speed. ([#496](https://github.com/flatland-association/flatland-rl/issues/496))
* D1 revise action required, acceleration/braking with pre-step speed. ([#496](https://github.com/flatland-association/flatland-rl/issues/496)) (#504)

### Features

* **distance map:** take edge lengths into account in distance map and decision point graph ([#526](https://github.com/flatland-association/flatland-rl/issues/526)) ([2ba8b92](https://github.com/flatland-association/flatland-rl/commit/2ba8b92650d827327a82569c6832283ed9923332))
* **env:** allow for different edge lengths in grid and graph model ([#526](https://github.com/flatland-association/flatland-rl/issues/526)) ([9883bd9](https://github.com/flatland-association/flatland-rl/commit/9883bd94ef398138901447b47a41d9898042b864))
* **env:** allow for different edge lengths in grid and graph model. ([#542](https://github.com/flatland-association/flatland-rl/issues/542)) ([e1cc810](https://github.com/flatland-association/flatland-rl/commit/e1cc8109a236d3caee311adb9cc175fb93d65638))
* **envs:** add skip_state_machine_update option to RailEnv ([d48038f](https://github.com/flatland-association/flatland-rl/commit/d48038fd34e137c048df40b2c0a309ba460e83be))
* **envs:** make load_new/from_graph/load_flatland_environment_from_file wrapping opt-in ([360809c](https://github.com/flatland-association/flatland-rl/commit/360809cdeb055fe72ab1a453b63953fccbe683a4))
* **evaluators:** bridge pre-refactor recorded episodes via shifted_malfunction option ([7e36bba](https://github.com/flatland-association/flatland-rl/commit/7e36bbaf5e2827f3493326c09cdc0220a1993716))
* **evaluators:** bridge pre-refactor recorded episodes via shifted_off_map_speed option ([8c2cc2b](https://github.com/flatland-association/flatland-rl/commit/8c2cc2bf44a9f46dee347138d79a81436c383009))
* **observations:** take edge lengths into account in tree observation and shortest path predictor ([#526](https://github.com/flatland-association/flatland-rl/issues/526)) ([1df0ff1](https://github.com/flatland-association/flatland-rl/commit/1df0ff1941667dfd2dad578921e5850b3d812a03))
* **rendering:** show agent progress along edges with non-unit lengths ([#526](https://github.com/flatland-association/flatland-rl/issues/526)) ([aacca4a](https://github.com/flatland-association/flatland-rl/commit/aacca4a6f4828345cd3b12a3950a794e93bf3b30))


### Bug Fixes

* align examples and notebooks with cell-entry actions and pass env to effects generator callbacks. ([#560](https://github.com/flatland-association/flatland-rl/issues/560)) ([d141776](https://github.com/flatland-association/flatland-rl/commit/d1417769b0014f351e42faa92c0c5b7795b8c08d))
* bootstrap speed_counter distance from None in direct on-map test setup ([06ab79b](https://github.com/flatland-association/flatland-rl/commit/06ab79bc4c24fb5691c71bae5b0780b1bffba31e))
* **ci:** clean up stale gist_dir before cloning in profiling-comment. ([#538](https://github.com/flatland-association/flatland-rl/issues/538)) ([288a970](https://github.com/flatland-association/flatland-rl/commit/288a970b4fca668902ac2b72a9580f1cc2c89ec5))
* **ci:** guard docker-publish against transitive skip poisoning from publish-test-pypi ([d2d607b](https://github.com/flatland-association/flatland-rl/commit/d2d607bc2d431e5400c83f5ae40a236c37212d82))
* **ci:** push docker images tagged with release version. ([#495](https://github.com/flatland-association/flatland-rl/issues/495)) ([d2d607b](https://github.com/flatland-association/flatland-rl/commit/d2d607bc2d431e5400c83f5ae40a236c37212d82))
* **core:** avoid OverflowError clearing transition bits under numpy&gt;=2 ([ca6ead1](https://github.com/flatland-association/flatland-rl/commit/ca6ead1ed94db56bfe3142a982b10c33f9f7bbc7))
* **core:** bound acceleration_delta and braking_delta by MAX_SPEED. ([99d869d](https://github.com/flatland-association/flatland-rl/commit/99d869d141e13e6f24302403ec24c24305569ce6))
* **core:** check SpeedCounter's initial speed with a ValueError. ([2393d95](https://github.com/flatland-association/flatland-rl/commit/2393d95664a2f45bd20a15e2491e0d0042dae0d4))
* **core:** convert float speed deltas exactly from their decimal value. ([8470584](https://github.com/flatland-association/flatland-rl/commit/8470584bee84b819f0632b6d1a010dc27351148a))
* **core:** convert numpy float max speeds from their decimal value before snapping. ([35c7625](https://github.com/flatland-association/flatland-rl/commit/35c7625fd1c67cdff19dfeb360babca73132bd9a))
* **core:** convert small negative and numpy float speed parameters to Fractions. ([f1c1797](https://github.com/flatland-association/flatland-rl/commit/f1c1797d26ee22389f3064abbf78048280e79b3a))
* **core:** keep exact delta conversion out of the max speed conversion cache. ([a69cbd0](https://github.com/flatland-association/flatland-rl/commit/a69cbd0658b6f59278cbf78925e31e29ae0d3922))
* **core:** name the converted value when a snapped max speed is out of range. ([296261b](https://github.com/flatland-association/flatland-rl/commit/296261b2fa7cac490f26cd7254c4101e27e1d1a2))
* **core:** name the pickled speed when an old pickle's max speed is invalid. ([9f8b986](https://github.com/flatland-association/flatland-rl/commit/9f8b9860fcd22d5682946d819ee76070c5533283))
* **core:** pass the env to effects generator callbacks. ([f6621f2](https://github.com/flatland-association/flatland-rl/commit/f6621f2f026f09ff3b1f6a45d2f29d06e85bc7da))
* **core:** snap float speed deltas to 1/n as max speeds are. ([cf906a5](https://github.com/flatland-association/flatland-rl/commit/cf906a5a6ea3fae90ebfe443db8a6ba6551024fa))
* correct WAITING speed invariant and rename distribute() to assert_speed_matches_if_movement_allowed(). ([104f288](https://github.com/flatland-association/flatland-rl/commit/104f288bea2f643ab4fbc809e3ea0848ce026841))
* D2.7 let `STOP_MOVING` complete an in-flight cell-boundary crossing. ([#509](https://github.com/flatland-association/flatland-rl/issues/509)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D4. make malfunction handler consistent with state by decrementing at beginning of step(). ([#510](https://github.com/flatland-association/flatland-rl/issues/510)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* declare action_valid as a real StateTransitionSignals field ([6f782c5](https://github.com/flatland-association/flatland-rl/commit/6f782c543bdf6ab3f7621935b3fed08eacc583b4))
* **deps:** cap numpy/contourpy/scipy to versions still supporting Python 3.11 ([b4378e4](https://github.com/flatland-association/flatland-rl/commit/b4378e48fe8afb19de94eb3a8c8cb2a2cbb7e8be))
* **deps:** re-pin networkx&lt;3.7 for Python 3.11 compatibility ([bbe190d](https://github.com/flatland-association/flatland-rl/commit/bbe190d56d92d30320de02f9389bc56d0c3a8efa))
* drop dead action_saver reference in trajectories notebook, re-execute ([0a39122](https://github.com/flatland-association/flatland-rl/commit/0a391221faa2d190ad3a1c1c73f3d09a1a62cdbb))
* drop redundant action_valid disjunct in _check_post_position_invariants ([#178](https://github.com/flatland-association/flatland-rl/issues/178)) ([549f895](https://github.com/flatland-association/flatland-rl/commit/549f895ee78924805a4ba725749550d710ff84f9))
* **edge lengths:** reject float edge lengths and keep int lengths as int. ([e83fd61](https://github.com/flatland-association/flatland-rl/commit/e83fd61761b566deb6aae4a4a439ff5486d60636))
* **env:** a denied crossing keeps the agent's distance instead of moving it up to the cell boundary. ([39f90c4](https://github.com/flatland-association/flatland-rl/commit/39f90c431f76679165982bf7b278d8d66f6454bf))
* **env:** agent banked at end of edge and restarting at full speed does loses distance in first step: no distance upon invalid action or forced stop . ([#545](https://github.com/flatland-association/flatland-rl/issues/545)) ([40ee658](https://github.com/flatland-association/flatland-rl/commit/40ee6582cbf82011952ae814b3551d99a0047b01))
* **env:** cross into the target edge like any other edge when the agent is not removed. ([e4ee29e](https://github.com/flatland-association/flatland-rl/commit/e4ee29e2d2447a6c0b23289fcf9d7c6411ce0e02))
* **envs:** correct SpeedCounter.is_cell_entry at full-speed crossings ([4cb6363](https://github.com/flatland-association/flatland-rl/commit/4cb6363efcd0d28b5bc1077daa85eee73ad83ae0))
* **envs:** decrement malfunction counter at start of step(), before generating new malfunctions ([a2ba638](https://github.com/flatland-association/flatland-rl/commit/a2ba6382c864ae8b71ca82c0b8787136e7be64c6))
* **envs:** derive agent state from live attributes, not the state machine ([f245321](https://github.com/flatland-association/flatland-rl/commit/f245321314b60bfbc5eed68e646c79612c3e6f56))
* **envs:** fail fast when a state-dependent malfunction condition runs on an unwrapped env ([0de91b5](https://github.com/flatland-association/flatland-rl/commit/0de91b57b0af0b90dbc68dbb3896d6460c9b8e7e))
* **envs:** fall back agent.state to derived_state() when state machine was never driven ([efdfabe](https://github.com/flatland-association/flatland-rl/commit/efdfabe0e19c442428c9d7334ff3bd69b8db62ac))
* **envs:** gate MALFUNCTION_OFF_MAP's promotion to MOVING on the real ready_to_depart formula ([e786aa4](https://github.com/flatland-association/flatland-rl/commit/e786aa4555ce95f4e3aaeede53267e5d1555a6d8))
* **envs:** grant STOPPED/MALFUNCTION-&gt;MOVING promotion optimistically, unify forced-stop banking ([8bc162b](https://github.com/flatland-association/flatland-rl/commit/8bc162bcbd6bc3d8934e441731a0862ed16a4574))
* **envs:** handle NaN in GraphTransitionMap.graph_entry_point_to_grid_entry_point ([5acc36c](https://github.com/flatland-association/flatland-rl/commit/5acc36c218fb8e593f15a56abee54f735f726170))
* **envs:** inconsistency when earliest_departure==1. ([#529](https://github.com/flatland-association/flatland-rl/issues/529)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* **envs:** normalize legacy pickled speed_counter state on load ([2d0ee3e](https://github.com/flatland-association/flatland-rl/commit/2d0ee3e24d208b6ea8929586e09a2c4b69c488c1))
* **envs:** remove ready_to_depart's elapsed_steps==1 special case ([6788c0a](https://github.com/flatland-association/flatland-rl/commit/6788c0a734c898ea594360f830890c012153ba87))
* **envs:** set next_entry_point consistently in load_legacy_static_agent ([7fd1515](https://github.com/flatland-association/flatland-rl/commit/7fd1515cfd24c47d899538129c1aec1bec5dde49))
* **env:** validate acceleration_delta, braking_delta and max speed when the env is built. ([#579](https://github.com/flatland-association/flatland-rl/issues/579)) ([4856ebf](https://github.com/flatland-association/flatland-rl/commit/4856ebfe268d092d787d6b8536791a4fddb30772))
* **evaluators:** stop reading agent.state directly for DONE checks ([c331c10](https://github.com/flatland-association/flatland-rl/commit/c331c1057d0d6d3f3f2b20ad65509ed0f6529de2))
* **evaluators:** write the speed deltas to env_stats as floats, as before. ([cf98e3a](https://github.com/flatland-association/flatland-rl/commit/cf98e3a64c3dd289213d1565e80209a290fa701e))
* **examples:** decide SingleAgentNavigationObs at the next entry point. ([730019f](https://github.com/flatland-association/flatland-rl/commit/730019f0f72088ddbbaf1660a25f10772d62b70a))
* **examples:** mark the overlapping prediction step, not the agent handle, in ObservePredictions. ([db8a2bb](https://github.com/flatland-association/flatland-rl/commit/db8a2bba2c7992e251b2382277fe917339eab1d0))
* exclude interactive_ai.py from the run_all_examples.py sweep ([ffe4e9d](https://github.com/flatland-association/flatland-rl/commit/ffe4e9dd19c56f4bd760836aa86cc7b71f01cf9d))
* **graph:** copy edge lengths in GraphTransitionMap.from_rail_env. ([3889529](https://github.com/flatland-association/flatland-rl/commit/38895290573fcc3b86bb2389e4f1e20cafff0d06))
* let STOP_MOVING complete an in-flight cell-boundary crossing ([1d34d9f](https://github.com/flatland-association/flatland-rl/commit/1d34d9f7c60cf543f3e1b294eab65f3b75a1cf58))
* make check_step_pre_post_conditions backward-compatible in the profiling script. ([5364bdd](https://github.com/flatland-association/flatland-rl/commit/5364bddf99caae4692b86a1032283831d2a2c730))
* **malfunctions:** count max_num_malfunctions per episode. ([51a268a](https://github.com/flatland-association/flatland-rl/commit/51a268af145b051927acd2eb595e1929761ba107))
* **malfunctions:** persist the conditional malfunction generator's count and block state. ([16269e1](https://github.com/flatland-association/flatland-rl/commit/16269e1253b4b95f96029e6f8263c6c772b3151e))
* **malfunctions:** reproduce the malfunctions on a reset with the same seed. ([#566](https://github.com/flatland-association/flatland-rl/issues/566)) ([3e30f9e](https://github.com/flatland-association/flatland-rl/commit/3e30f9ef4dd0ac277c5870d55b46ac6a410aa9c8))
* **malfunctions:** start the malfunction generator over on reset, so a seeded reset reproduces the malfunctions. ([01a3015](https://github.com/flatland-association/flatland-rl/commit/01a30153278fd9c8055a5983beed659a6e98350a))
* **notebooks:** import display/HTML from IPython.display instead of IPython.core.display ([2b60440](https://github.com/flatland-association/flatland-rl/commit/2b604404ae030e2a2d1e48cb07c195862735defa))
* **notebooks:** remove stray indentation before check_socket def in test_service.ipynb ([661b153](https://github.com/flatland-association/flatland-rl/commit/661b153e54e70584bcaa3dbc2cacbf450e46e652))
* **observations:** start the perturbed tree observation's malfunction generator over on reset. ([64a2584](https://github.com/flatland-association/flatland-rl/commit/64a25842150a4531c42111ac07da155480401c8b))
* pass -o to unzip in CI workflows to avoid interactive overwrite prompt ([4547608](https://github.com/flatland-association/flatland-rl/commit/4547608d9a7c6eea0ffeaec64c691e822fab68c8))
* **persistence:** persist fractional edge lengths in msgpack files. ([27516b6](https://github.com/flatland-association/flatland-rl/commit/27516b6e08bcb20ec7f062d01e3e9dd9f2093e45))
* **persistence:** save whether the env updates its state machine and restore it on load. ([ba95f93](https://github.com/flatland-association/flatland-rl/commit/ba95f933ff2fad1fc654c602a6fdd641937e02ec))
* **persistence:** start the state machine from the derived state when loading a mid-episode env with state machine updates. ([3971374](https://github.com/flatland-association/flatland-rl/commit/3971374588674bafe69f1fcfb230bf20b1cee801))
* **rail_env:** ready_to_depart excludes a DONE agent ([dd9999b](https://github.com/flatland-association/flatland-rl/commit/dd9999b69308f84582086f92a77c77675fbe044b))
* **rail_env:** scope action_invalid_on_rail to on-map context ([978523d](https://github.com/flatland-association/flatland-rl/commit/978523dc632fbe3ec332e23b091dba83a62335c0))
* rename stale agent.current_configuration references in the InteractiveAI callback. ([3cbac25](https://github.com/flatland-association/flatland-rl/commit/3cbac25f34e8051e24002f224a7e73a6d1c86da9))
* rename stale agent.current_configuration/initial_configuration references in malfunction tests ([93866e5](https://github.com/flatland-association/flatland-rl/commit/93866e5aa47a2ac27992d8dd8d53eb2d0fda51f8))
* **rewards:** count every intermediate stop served on time in PunctualityRewards. ([0188f56](https://github.com/flatland-association/flatland-rl/commit/0188f56ab2ef66119ad2837c648d1dbbe2bfa251))
* **rewards:** count every intermediate stop served on time in PunctualityRewards. ([#584](https://github.com/flatland-association/flatland-rl/issues/584)) ([c2a6c89](https://github.com/flatland-association/flatland-rl/commit/c2a6c89cc00d30cd5989a73804755c228d318f8e))
* **rewards:** serve an intermediate stop only with a halt at speed 0, in DefaultRewards and PunctualityRewards alike. ([0eb5672](https://github.com/flatland-association/flatland-rl/commit/0eb567273c27ea04c8f1923d93b47443f4b11ec3))
* **speed counter:** make crossed keyword-only in SpeedCounter.set(). ([c4049d7](https://github.com/flatland-association/flatland-rl/commit/c4049d7f066cd96b85ae89f53137e74504681b95))
* **speed counter:** make crossed keyword-only in SpeedCounter.set(). ([#575](https://github.com/flatland-association/flatland-rl/issues/575)) ([ac932d1](https://github.com/flatland-association/flatland-rl/commit/ac932d16777854ec3a5e9659319808ab660b2791))
* **tests:** de-flake test_env_generator_no_seed_but_post_seed ([22dbcd2](https://github.com/flatland-association/flatland-rl/commit/22dbcd249a019d9eec909d8badd0c2e262afb966))
* **tests:** de-flake test_env_generator_no_seed_but_post_seed. ([#523](https://github.com/flatland-association/flatland-rl/issues/523)) ([22dbcd2](https://github.com/flatland-association/flatland-rl/commit/22dbcd249a019d9eec909d8badd0c2e262afb966))
* **tests:** use current_entry_point=None for off-map fixture agents in test_timetable_generator ([9750ae3](https://github.com/flatland-association/flatland-rl/commit/9750ae3330c8faa856642c7951624916d4d600f3))
* **timetable:** keep timetable entries whole steps with edge lengths ([923113b](https://github.com/flatland-association/flatland-rl/commit/923113b21ce65fbadd5b83ff3f1105785e5522f2))
* **trajectories:** honor skip_state_machine_update when reloading envs ([67812cc](https://github.com/flatland-association/flatland-rl/commit/67812cc828e5d003e7ac4f04a0597d74a9d28c48))
* **trajectories:** honor skip_state_machine_update when reloading envs ([#541](https://github.com/flatland-association/flatland-rl/issues/541)) ([9eec95d](https://github.com/flatland-association/flatland-rl/commit/9eec95df079e83afa1dd71ef8fededca7455dd66))
* **trajectories:** keep the saved state machine setting when the command line loads an env without the option. ([7cf9757](https://github.com/flatland-association/flatland-rl/commit/7cf975743eea24c53f62d8bbc5b0e270f1da602a))
* **trajectories:** read graph node ids not of tuple form back unchanged from trains positions ([8948237](https://github.com/flatland-association/flatland-rl/commit/8948237609ebf2eb3d7bb99cb778aa6c3bf99bba))
* **trajectories:** read graph node ids not of tuple form back unchanged from trains positions. ([#543](https://github.com/flatland-association/flatland-rl/issues/543)) ([3a66efe](https://github.com/flatland-association/flatland-rl/commit/3a66efe96c6c9fcdd293cbeefec0c01e369db0fc))
* **trajectories:** read tuple rewards back under pandas 3. ([5652dbc](https://github.com/flatland-association/flatland-rl/commit/5652dbccaccb6604ed1b840edf4b78710e3221ae))
* **trajectories:** restore skip_state_machine_update=False for policy_runner's own env ([f66cbfe](https://github.com/flatland-association/flatland-rl/commit/f66cbfe257aba88ee0586a7f425928b1fdfcf44d))
* **transition map:** reject edge lengths for non-existent edges ([20320dc](https://github.com/flatland-association/flatland-rl/commit/20320dcd4f1cba122721311f5b09b0d48bffb732))
* **transition map:** return a read-only view of the edge lengths. ([610a28e](https://github.com/flatland-association/flatland-rl/commit/610a28e966c600aa78b94aa71c14161727579384))
* update malfunction/variable-speed tests for the next_entry_point invariant and cell-entry timing ([5db0031](https://github.com/flatland-association/flatland-rl/commit/5db003171087104e0ca6c3b30c6030a9700cc614))
* use pre-step speed for distance/exit-readiness, fix malfunction-interruption distance wrap ([def0a90](https://github.com/flatland-association/flatland-rl/commit/def0a900ebd287ba339be6bbadc6fcd8b1599f43))
* **utils:** use derived_state() for render visibility, not raw agent.state ([c239ba6](https://github.com/flatland-association/flatland-rl/commit/c239ba6b1f963103525f93a982347fe02009c5d6))


### Performance Improvements

* disable RailEnv's step-invariant assertions by default in the performance-profiling script. ([bed60b7](https://github.com/flatland-association/flatland-rl/commit/bed60b7bc399a6c28ee4a0481b5fbeaa37ecb494))
* **distance map:** compute the shortest path length without rebuilding the path. ([4221063](https://github.com/flatland-association/flatland-rl/commit/4221063cef2003f4a1b4ec3dc0b0c24cb1ffa51b))
* **distance map:** keep a float grid distance map for whole-number edge lengths. ([ba45ccf](https://github.com/flatland-association/flatland-rl/commit/ba45ccfee7a247a7fb6f40051bb35c2edb928022))
* **envs:** cache empty reward dict template instead of rebuilding via fromkeys ([9e01a60](https://github.com/flatland-association/flatland-rl/commit/9e01a60d41fde33889d585d67324bf5a7042d6fc))
* **envs:** drop ineffective lru_cache on candidate_ methods, share zero-Fraction constant ([5c9d65f](https://github.com/flatland-association/flatland-rl/commit/5c9d65f7fe9794b1d9df4db712dae2fd6172bd9b))
* **envs:** fix Fraction-vs-float comparison hotspot, dedupe agent_targets frozenset ([aded275](https://github.com/flatland-association/flatland-rl/commit/aded275023bf8347e50e449347bb2fd63fad1089))
* **envs:** skip lru_cache'd float-tolerance conversion for already-Fraction speed ([3d834da](https://github.com/flatland-association/flatland-rl/commit/3d834da39f53b8d4261a7fa1032c8795ddd47115))
* **graph:** validate graph edge lengths once and cache has_edge_lengths ([5148dc6](https://github.com/flatland-association/flatland-rl/commit/5148dc6a11a1b4624131556d30320dc10372367d))
* **rail_env:** dedupe boolean flag computation across step() loops and candidate_ methods ([1960eb1](https://github.com/flatland-association/flatland-rl/commit/1960eb13271c4af68f6617bb9ac769b543870101))
* **rail_env:** reorder candidate_ methods' branches by empirical frequency ([5a19eaf](https://github.com/flatland-association/flatland-rl/commit/5a19eaf94025429fdfa71d87834fc1642dacadff))
* **rail_env:** restructure PreStepSnapshot to one struct per agent ([39fa75b](https://github.com/flatland-association/flatland-rl/commit/39fa75ba402f3a37223f4bd43ecd93a51b218379))
* **rail_env:** skip cell_exit computation entirely for off-map agents ([805a82e](https://github.com/flatland-association/flatland-rl/commit/805a82e461c6dbf5a721a0f953acb2325dda0cd7))


### Reverts

* re-pin pandas&lt;3, CI caught a real pandas 3.0 regression ([b233eaf](https://github.com/flatland-association/flatland-rl/commit/b233eaf840462d92241dc75f1999bcbe9a38bf3b))


### Code Refactoring

* D1 revise action required, acceleration/braking with pre-step speed. ([#496](https://github.com/flatland-association/flatland-rl/issues/496)) ([#504](https://github.com/flatland-association/flatland-rl/issues/504)) ([925b147](https://github.com/flatland-association/flatland-rl/commit/925b147853f667a8de44d25e0ea9f3c875ddae7f))
* D1* stopped -&gt; moving should never accumulate distance. ([#513](https://github.com/flatland-association/flatland-rl/issues/513)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D2.1 rename configuration to entry points. ([#499](https://github.com/flatland-association/flatland-rl/issues/499)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D2.2 agents live on "edges" aka. configuration. ([#500](https://github.com/flatland-association/flatland-rl/issues/500)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D2.3 actions are applied at cell entry (design change). ([#501](https://github.com/flatland-association/flatland-rl/issues/501)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D2.3b position update post conditions and step() cleanup. ([#502](https://github.com/flatland-association/flatland-rl/issues/502)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D3 initialize speed/distance to None instead of max speed when off map (changes behaviour upon map entry when not full acceleration delta). ([#511](https://github.com/flatland-association/flatland-rl/issues/511)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D5/6 map entering cleanup (malfunction or no malfunction). ([#515](https://github.com/flatland-association/flatland-rl/issues/515)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D6* cleanup candidate definitions. ([#518](https://github.com/flatland-association/flatland-rl/issues/518)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D6* cleanup collect and distribute in step(). ([#514](https://github.com/flatland-association/flatland-rl/issues/514)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* D6* step() cleanup from pre-post. ([#517](https://github.com/flatland-association/flatland-rl/issues/517)) ([9864941](https://github.com/flatland-association/flatland-rl/commit/9864941cc502ff45b86ed0b9a06c9d15325a41cb))
* rename Configuration/ConfigurationType to EntryPoint across flatland-rl. ([7599b96](https://github.com/flatland-association/flatland-rl/commit/7599b962bc60d02899986ef7ace3858da813fcb2))
* revise action required, acceleration/braking with pre-step speed. ([#496](https://github.com/flatland-association/flatland-rl/issues/496)) ([925b147](https://github.com/flatland-association/flatland-rl/commit/925b147853f667a8de44d25e0ea9f3c875ddae7f))

## [4.3.0](https://github.com/flatland-association/flatland-rl/compare/v4.2.6...v4.3.0) (2026-08-10)


### Features

* **backend:** fix edge case in link map. ([477b564](https://github.com/flatland-association/flatland-rl/commit/477b56458a61c68b82a6c3a0d1d8d19619cefc2a))
* **baseimage:** add base image. ([#456](https://github.com/flatland-association/flatland-rl/issues/456)) ([6992491](https://github.com/flatland-association/flatland-rl/commit/69924913baf015208b28b67d205e8031b0e3cf59))
* **chore:** add is deadend/straight/one_one for rail env transitions. ([274275b](https://github.com/flatland-association/flatland-rl/commit/274275b51af5dc5782596142d353107c07e1b821))
* fix case when the mapped cells are not neighbors. ([909efa2](https://github.com/flatland-association/flatland-rl/commit/909efa2cc00931dc24f9ed88bda2727acb6bf451))
* **grid4-utils:** add find_connected_cells flood-fill from an open set. ([8d5a723](https://github.com/flatland-association/flatland-rl/commit/8d5a723ead4ec5bc5d43b86ff5cb79127ffa7adc))
* handle double slips in link map. ([e7c3a59](https://github.com/flatland-association/flatland-rl/commit/e7c3a5920c2226a3dc85950de3fc2ed8d604ddf2))
* interface for exposing stations and inter-city lines in rail env and rail generators. ([#441](https://github.com/flatland-association/flatland-rl/issues/441)) ([0d341ce](https://github.com/flatland-association/flatland-rl/commit/0d341cee5e750a7467b4ac5a0515d4ef9cbbad92))
* **policy runner:** add possibility to change the policy with corresponding obs builder. ([890b687](https://github.com/flatland-association/flatland-rl/commit/890b6872ee31a334b7d1d9c867e96e8dcf7437a2))
* **rail generator:** expose stations and inter-city lines. ([d826504](https://github.com/flatland-association/flatland-rl/commit/d8265048e82e2e02705950a790831801ce0ae5cd))
* **rail-generator:** ban inter-city fibre search from cutting through inner-city tracks. ([fef9f0e](https://github.com/flatland-association/flatland-rl/commit/fef9f0e3c2a4ca842745465adee099d8ec7c0680))
* **rewards:** add delay rewards. ([#486](https://github.com/flatland-association/flatland-rl/issues/486)) ([6e395f8](https://github.com/flatland-association/flatland-rl/commit/6e395f8c41faf1fbbd0e39d0a2ec958955452e14))
* **rewards:** add ecml2026 fine-grained-rewards. ([#454](https://github.com/flatland-association/flatland-rl/issues/454)) ([15998d4](https://github.com/flatland-association/flatland-rl/commit/15998d4f42018e4930dc9838918205fced195368))


### Bug Fixes

* __getstate__ crashes with AttributeError when condition is a plain callable. ([ced02bc](https://github.com/flatland-association/flatland-rl/commit/ced02bc8734a3769bc69b9e3ace9932cdb23dddc))
* **ci:** verify CI-env image is pullable, not just that its manifest … ([#494](https://github.com/flatland-association/flatland-rl/issues/494)) ([0854483](https://github.com/flatland-association/flatland-rl/commit/0854483c3475435dabb2e376051e7f4f0cf3c77b))
* **evaluator-service:** supported client versions fails if flatland is not installed in env. ([#455](https://github.com/flatland-association/flatland-rl/issues/455)) ([bf6e5f2](https://github.com/flatland-association/flatland-rl/commit/bf6e5f2dd784edebc01d7a935056a2498e363196))
* global obs gym. ([ec9c1c7](https://github.com/flatland-association/flatland-rl/commit/ec9c1c78155f9ad55e0650b0907feea5ffdd69bb))
* global obs gym. ([26de6ca](https://github.com/flatland-association/flatland-rl/commit/26de6ca645212715af0e43d378e3527a857a5395))
* **persistence:** combine effects_generator override in set_full_state instead of discarding it ([c61f68a](https://github.com/flatland-association/flatland-rl/commit/c61f68a7ca398754e93629d9785a48f47a9e07a7))
* **persistence:** keep serialized agent targets hashable for older readers ([3b68a29](https://github.com/flatland-association/flatland-rl/commit/3b68a29e177e88d240eb2167dbad8d0a78fcdb88))
* **persistence:** keep serialized agent.targets hashable for older readers. ([#491](https://github.com/flatland-association/flatland-rl/issues/491)) ([3b68a29](https://github.com/flatland-association/flatland-rl/commit/3b68a29e177e88d240eb2167dbad8d0a78fcdb88))
* **persistence:** replace effects_generator instead of combining it, matching obs_builder/rewards. ([394e3fe](https://github.com/flatland-association/flatland-rl/commit/394e3fede4101c7a85e383d9bcb7f6d896016866))
* **persistence:** restore dev_obs_dict guarded by its own presence check. ([399e184](https://github.com/flatland-association/flatland-rl/commit/399e1848f737d897919c2d8d042c53d7ce1cbea0))
* **policy-runner:** cleanup. ([582a607](https://github.com/flatland-association/flatland-rl/commit/582a6078c63360484971aa428c5332f1fe8192e9))
* **policy-runner:** CLI fork uses source's ep_id instead of user's. ([0429a37](https://github.com/flatland-association/flatland-rl/commit/0429a37f8850f9e3bb1008e84dd1cd3a8959c78a))
* **policy-runner:** restore clear error and regression test for env/trajectory step mismatch. ([f6c13fa](https://github.com/flatland-association/flatland-rl/commit/f6c13fa46afcf493bf4c205771e435c3a5f95b89))
* py310 numpy dtype. ([#492](https://github.com/flatland-association/flatland-rl/issues/492)) ([b41a964](https://github.com/flatland-association/flatland-rl/commit/b41a9643eb871e50c5bd4be337b25add15d69ad1))
* **rail-generator:** fix city naming overflow and drop redundant path search. ([69cab66](https://github.com/flatland-association/flatland-rl/commit/69cab665ec74f4c9465ad03768f5fdca113dadd6))
* **rail-generator:** replace remaining debug print with warnings.warn. ([cd53b3e](https://github.com/flatland-association/flatland-rl/commit/cd53b3ecaf6c7cdd805fe7930b12fc39a470b315))
* **rail-generator:** skip empty/mismatched inter-city connections. ([cbad3c6](https://github.com/flatland-association/flatland-rl/commit/cbad3c68fd9f0c1cd14cb7041e289de16ef25c99))
* **rewards:** collision penalty should not apply when controller issues the `STOP` action. ([#452](https://github.com/flatland-association/flatland-rl/issues/452)) ([27b4c4b](https://github.com/flatland-association/flatland-rl/commit/27b4c4bb3860eab3106a81160119df2c3d1fa7d2))
* **rewards:** intermediate stop served if train stops at any halting cell of the station ([#453](https://github.com/flatland-association/flatland-rl/issues/453)) ([7db80f3](https://github.com/flatland-association/flatland-rl/commit/7db80f34cd06771a4a439fbb81fb3e867ef7cdf4))
* **rewards:** normalization BaseDefaultRewards affecting also BaseECML2026Rewards. ([#457](https://github.com/flatland-association/flatland-rl/issues/457)) ([a4d5b0a](https://github.com/flatland-association/flatland-rl/commit/a4d5b0a7420d79f8b9cdc52e4375f2d3f69c6cb3))
* **sparse rail gen:** one link per gate-gate pair according to data model. ([#451](https://github.com/flatland-association/flatland-rl/issues/451)) ([4da01ed](https://github.com/flatland-association/flatland-rl/commit/4da01ed908df69540d3b22f340959ead464fd613))
* **tests:** de-flake test_env_generator_no_seed. ([#493](https://github.com/flatland-association/flatland-rl/issues/493)) ([1ad097f](https://github.com/flatland-association/flatland-rl/commit/1ad097f05750e7e915b4e6e5a731fbdb2b290781))
* **trajectories:** replay-to-step fallback drops obs_builder/rewards/effects_generator overrides. ([d0f92a0](https://github.com/flatland-association/flatland-rl/commit/d0f92a078b07e604f8c5f81b9ba120f875c80437))
* Zero-arg construction defers a TypeError to deep inside env.step(). ([8c363af](https://github.com/flatland-association/flatland-rl/commit/8c363af65b7327b24ebd51db9e32570c906d1a26))


### Performance Improvements

* **core:** add Cython to performance profiling. ([191c30b](https://github.com/flatland-association/flatland-rl/commit/191c30ba6cb07f7ec423f921aa86d8d8d6557fa6))
* **core:** profile get-k-shortest-paths. Define performance threshold for step profiling. ([#448](https://github.com/flatland-association/flatland-rl/issues/448)) ([2cc09ca](https://github.com/flatland-association/flatland-rl/commit/2cc09ca48c9a111adf798f5c70a78b1cf168bb69))
* **core:** use Cython for state machine and states. ([#449](https://github.com/flatland-association/flatland-rl/issues/449)) ([b70137c](https://github.com/flatland-association/flatland-rl/commit/b70137cb4206ac5595e67ded4007c03ddaed6cf2))
* **rewards:** use dict.from_keys from tuple instead of comprehension from set. ([#484](https://github.com/flatland-association/flatland-rl/issues/484)) ([90359df](https://github.com/flatland-association/flatland-rl/commit/90359df7775ac20037a11f138c718f660784704a))
* **shortest paths:** use default dict to avoid greedy initialization. ([c40874f](https://github.com/flatland-association/flatland-rl/commit/c40874fec0e7d4f0990204b35dc894feaf42ef8e))
* **shortest paths:** use heap per length to avoid iterating through all paths in the heap. ([997898b](https://github.com/flatland-association/flatland-rl/commit/997898b3dc3d52134284ba983f2173ebf64ba16d))


### Miscellaneous Chores

* release 4.2.7 ([4c58875](https://github.com/flatland-association/flatland-rl/commit/4c58875c8a42109802fe68a08d2b13b9f1533bc4))
* release 4.3.0 ([9b1b014](https://github.com/flatland-association/flatland-rl/commit/9b1b014aba17aacf297d4a43a531ee5523aa14c9))

## [[v4.2.6]](https://github.com/flatland-association/flatland-rl/compare/v4.2.5...v4.2.6) 2026-06-01

### Added

* feat(cli): allow all click commands to be run as module. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/430

### Changed

* chore(docs): prepare release notes v4.2.5. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/416
* chore(deps-dev): bump jupyter-server from 2.17.0 to 2.18.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/417
* chore(deps): bump gitpython from 3.1.46 to 3.1.47 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/411
* chore(deps-dev): bump jupyterlab from 4.5.2 to 4.5.7 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/414
* chore(deps-dev): bump notebook from 7.5.2 to 7.5.6 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/413
* chore(deps): bump urllib3 from 2.6.3 to 2.7.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/421
* chore(deps-dev): bump mistune from 3.2.0 to 3.2.1 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/418
* chore(deps): bump gitpython from 3.1.47 to 3.1.50 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/420
* chore(deps): bump idna from 3.11 to 3.15 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/422
* chore: pin redis<8. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/431

### Fixed

* perf(core): cache fraction comparisons. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/427
* perf(core): add caching speed counter and rewards. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/428
* perf(core): improve performance of shortest path finding by caching `Waypoint` hashes. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/426

## [[v4.2.5]](https://github.com/flatland-association/flatland-rl/compare/v4.2.4...v4.2.5) 2026-05-1

### Added

* feat: pessimistic action required. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/401
* feat(rewards): add minimum penalty for target not reached. by @CleverManu in https://github.com/flatland-association/flatland-rl/pull/397
* feat: ecml2026 competition reward by @CleverManu in https://github.com/flatland-association/flatland-rl/pull/402
* feat(RailEnvPersister): allow persistence of several malfunction generators (2). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/398
* feat(RailEnvPersister): generalize effects generator serialization (3). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/407

### Changed

* chore: add macos system file to gitignore. by @manuschn in https://github.com/flatland-association/flatland-rl/pull/392
* chore(deps): bump aiohttp from 3.13.3 to 3.13.4 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/395
* chore(deps): bump requests from 2.32.5 to 2.33.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/390
* chore(deps): bump pygments from 2.19.2 to 2.20.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/393
* chore(deps): bump pillow from 12.1.1 to 12.2.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/399
* chore(deps-dev): bump pytest from 9.0.2 to 9.0.3 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/400
* chore(deps): bump lxml from 6.0.2 to 6.1.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/405
* chore(deps-dev): bump python-dotenv from 1.2.1 to 1.2.2 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/404
* chore(deps-dev): bump nbconvert from 7.17.0 to 7.17.1 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/403
* refactor(RailEnvPersister): cleanup malfunction generator deserialization (1). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/406

### Fixed

* fix: line and timetable generators from file. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/408
* fix: evaluation of ECML2026Rewards. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/410
* fix: normalization of ECML2026Rewards. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/412

## [[4.2.4]](https://github.com/flatland-association/flatland-rl/compare/v4.2.3...v4.2.4) 2026-03-19

### Added

* feat: ignore paths leading out of the grid in `get_k_shortest_paths`. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/347
* feat(graph): make actions on graph independent of underlying graph (graph generalization part 1). by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/317
* feat(graph): refactor abstract and graph rail env (graph generalization part 2). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/351
* feat(graph): generalize env step to be grid-agnostic (graph generalization part 3). by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/353
* feat(graph): generalize distance map (graph generalization part 4). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/356
* feat(graph): partially fix graph transition map for symmetric switches (graph generalization part 5). by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/361
* feat(graph): inject malfunction generator in `from_rail_env` (graph generalization part 6). by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/365
* feat(rewards): add base class for fine-grained default rewards. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/357

* feat(rewards): support for multiple visits. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/377
* feat(persistence): persist level free crossings. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/381
* feat(graphics): add visual element level free. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/380
* feat(rendering): render all station cells not just targets. by @CleverManu in https://github.com/flatland-association/flatland-rl/pull/374
* feat: departure malfunction generator. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/383

### Changed

* chore: update dependencies, comply with upstream DLA. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/349
* chore(deps): bump protobuf from 6.33.4 to 6.33.5 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/350
* chore: update dependencies, comply with upstream DLA. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/352
* ci: increase number of retries and retry delay for notebooks. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/355
* ci: pin setuptools for running profiling on older Flatland versions. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/359
* chore(deps-dev): bump nbconvert from 7.16.6 to 7.17.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/358
* chore: update dependencies, comply with upstream DLA (part 3). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/354
* chore(deps): bump pillow from 12.1.0 to 12.1.1 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/360
* ci: bump supercharge/redis-github-action@1.7.0 to 1.8.1. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/362
* ci: disable notebooks-3.10 as failing too often. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/369
* ci: fix missing env py3.13-notebooks-no-pickle. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/371
* docs: parameters docs from init to class-level in order to fix Sphinx rendering. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/370
* refactor: drop redundant get valid move actions. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/372
* chore: add verbose flag for trajectory analysis. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/373
* test: do not skip reward comparison any more. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/375
* chore: bump deprecated gha checkout and setup-python versions to v6. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/385
* chore(deps-dev): bump tornado from 6.5.4 to 6.5.5 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/384
* chore(deps): bump pyasn1 from 0.6.2 to 0.6.3 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/387
* refactor: generators receive random state from env only, deprecate random-stateful generators. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/341

### Fixed

* fix: use fractional speed and distance. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/376

## [[4.2.3]](https://github.com/flatland-association/flatland-rl/compare/v4.2.2...v4.2.3) 2026-01-30

### Added

* feat(trajectory API): allow combination --seed with --env. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/299
* feat(Trajectory API): add cli option for callbacks to policy runner. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/305
* feat(trajectory API): statistical analysis of trajectories. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/303
* feat: add optional direction at target for `get_k_shortest_paths`. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/344
* feat: add cli options for callbacks to policy grid runner cli. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/340
* feat: add cutoff option to k shortest paths. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/345
*

### Changed

* chore(deps-dev): bump jupyterlab from 4.4.6 to 4.4.8 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/293
* refactor(env generator): allow for seed None in env_generator. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/300
* refactor(dla): avoid env in dla policy init, get it from observation. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/297
* docs: fix status badge. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/309
* refactor(trajectories API): simplify policy runner API. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/307
* feat(trajectory API): data analysis cli. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/308
* refactor(trajectory API): allow policy and observation builder to be passed through env var. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/311
* refactor(trajectory analysis): extract method. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/315
* ci: add testcontainers dev dependency for DLA test. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/320
* ci: free disk space before running tests. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/324
* chore(deps): bump urllib3 from 2.5.0 to 2.6.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/323
* chore(deps): bump fonttools from 4.59.1 to 4.61.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/322
* chore(deps): update pip dependencies. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/295
* chore(deps): bump pyasn1 from 0.6.1 to 0.6.2 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/339
* chore(deps-dev): bump wheel from 0.45.1 to 0.46.2 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/343
* refactor(trajectoy API): rename colum`normalized_reward`. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/342

### Fixed

* !fix(ml-RLlib): RLlib compatibility: no rewards after (single) agent is done. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/302
* fix(env-generator): avoid division by zero. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/306
* fix(trajectories API): fix float comparison. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/310
* fix(policy runner): fix missing reset without re-generating in policy runner. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/312
* fix(policy runner): regression if `--env-path` and `--seed` is provided according to poliy runner cli description. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/313
* fix(policy runner, evaluator callbacks): fix computation of `normalized_reward` in evaluator callback and and policy runner. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/314
* perf(Trajectory Evaluator): Pandas lookups are very slow, add caching. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/318
* fix: ignore failing on invalid initial direction. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/319
* fix: ignore failing on invalid initial direction. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/321
* fix: correct waypoint tracking in DefaultRewards by @florath in https://github.com/flatland-association/flatland-rl/pull/328
* fix: directions at intermediate waypoints in sparse line generator. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/335
* fix: prevent duplicate reward calculation for completed agents by @florath in https://github.com/flatland-association/flatland-rl/pull/329

## [[4.2.2]](https://github.com/flatland-association/flatland-rl/compare/v4.2.1...v4.2.2) 2025-09-26

### Added

* feature: offline evaluation. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/272
* feature: add routing flexibility to intermediate waypoints. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/271
* feat(policy runner): additional options and fixes. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/276

### Changed

* feat: Use GraphTransitionMap with RailEnv. refactor: Use Generic Type Hints for the Core / Envs Levels. Pull-up to core of several components. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/257
* perf(trajectories): improve collecting during policy run. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/283
* test: verify known flatland bugs from maze release 2 are fixed. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/273
* ci: run checks workflow upon push to main. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/288
* chore: update dependency post merge flatland baselines by @chenkins in https://github.com/flatland-association/flatland-rl/pull/289
* ci: fix condition run benchmarks on main. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/290
* chore: Release Notes 4.2.2. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/287
* ci: fix tests in publish workflows. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/291

## [[4.2.1]](https://github.com/flatland-association/flatland-rl/compare/v4.2.0...v4.2.1) 2025-09-03

### Added

* feature: Shortest Path Policy. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/268
* feature: basic support for Multi-Objective Reinforcement Learning (MORL). by @chenkins in https://github.com/flatland-association/flatland-rl/pull/269

## [[4.2.0]](https://github.com/flatland-association/flatland-rl/compare/v4.1.4...v4.2.0) 2025-08-29

### Added

* feature: Support version ranges in evaluator service. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/261
* feature: Add observation perturbations. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/255
* feature: Minor disruptions with faster recovery times at train stations. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/263

## [[4.1.4]](https://github.com/flatland-association/flatland-rl/compare/v4.1.3...v4.1.4) - 2025-08-16

### Added

* feature: add clone_from other env. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/249
* feature: Trajectory rollout with rllib checkpoint. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/253
* feature: Improve Trajectory API fork: load the latest snapshot and run from there instead of from beginning. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/254

### Changed

* Bump urllib3 from 2.4.0 to 2.5.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/233
* Bump pillow from 11.2.1 to 11.3.0 by @dependabot[bot] in https://github.com/flatland-association/flatland-rl/pull/246
* refactor: malfunction generation as effects generator. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/232
  and https://github.com/flatland-association/flatland-rl/pull/258
* refactor: `Policy.act` should not require handle. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/250
* Cache random state to generate cached random values instead of random values themselves. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/256

## [[4.1.3](https://github.com/flatland-association/flatland-rl/compare/v4.1.2...v4.1.3)] - 2025-06-20

### Added

* Enhance Trajectory Runner API: clone/fork trajectory and run policy from intermediate step. Add rewards and dones to Trajectory API and regression tests, add
  callback for observation and info_dict snapshoting. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/222
* Add retries to tox notebooks env. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/227
* 142 verify required and missing requirements. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/225
* Bump torch from 2.7.0 to 2.7.1 by @dependabot in https://github.com/flatland-association/flatland-rl/pull/229
* Bump requests from 2.32.3 to 2.32.4 by @dependabot in https://github.com/flatland-association/flatland-rl/pull/231

### Fixed

* Bugfix action serialization in Trajectory API. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/226
* Fix path type conversion trajectory API cli. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/228

## [[4.1.2](https://github.com/flatland-association/flatland-rl/compare/v4.1.1...v4.1.2)] - 2025-05-23

### Added

* Add 4.1.1 to list of versions to be profiled. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/212
* 116 Add support for py 3.13 by @chenkins in https://github.com/flatland-association/flatland-rl/pull/121

### Fixed

* Fix passing observation builder to RailEnv in FlatlandRemoteClient. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/215

### Changed

* Refactor action preprocessing. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/214
* Performance Tuning step function part III: TrainState/StateTransitionSignals data types and object lifecycle. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/210
* Drop pkg_resources as it is deprecated and removed in Python 3.12. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/221

## [[4.1.1](https://github.com/flatland-association/flatland-rl/compare/v4.1.0...v4.1.1)] - 2025-05-16

### Added

* Add tqdm_kwargs to create_from_policy as well. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/198
* Add regression DLA against saved trajectories. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/208

### Fixed

* Fix is_cell_entry of SpeedCounter.__setstate__ by @castagna-a in https://github.com/flatland-association/flatland-rl/pull/199

### Changed

* Remove obsolete parameters in rewards function. Add math references. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/201
* Improved offset for agent debug. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/209
* 196-performance-step-function by @chenkins in https://github.com/flatland-association/flatland-rl/pull/203
* 86 Performance Speed-Up MotionCheck and Code/Documentation Cleanup. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/87

## [[4.1.0](https://github.com/flatland-association/flatland-rl/compare/v4.0.6...v4.1.0)] - 2025-03-31

### Added

* 134 Add Effects Generator. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/156
* 158 Trajectory cli (runner, evaluator) improvements. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/193
* Add configuration option for non-default URL for InteractiveAI events, context and historic API. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/191

### Fixed

* Add graph_to_digraph.drawio.png required by graph demo notebook. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/189

### Changed

* 179 Simplify step function by @chenkins in https://github.com/flatland-association/flatland-rl/pull/182

## [[4.0.6](https://github.com/flatland-association/flatland-rl/compare/v4.0.5...v4.0.6)] - 2025-03-21

### Added

* Update CHANGELOG.md by @chenkins in https://github.com/flatland-association/flatland-rl/pull/159
* 125/96 Episodes with malfunction for benchmarking and regression tests. 8 Policy abstraction. by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/131
* 135 Add Flatland callbacks. Refactor trajectories. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/157
* 73 Get Pettingzoo example to work again. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/102
* Bump jinja2 from 3.1.5 to 3.1.6 by @dependabot in https://github.com/flatland-association/flatland-rl/pull/155
* 172 Add check mutually exclusive cell occupation and fix step function edge cases malfunction by @chenkins
  in https://github.com/flatland-association/flatland-rl/pull/171
* 148 Simplify action preprocessing. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/163
* 148 Fix action preprocessing. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/183
* 140 Rail, Line and Timetable from File Generators. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/141
* 111 Variable Speed Profiles. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/136
* InteractiveAI Integration. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/152

### Fixed

* fix: Add tox benchmark environment again. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/167
* Fix benchmarks. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/169
* Fix graph demo visualization. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/170
* 161 Split unit tests and slow ml tests in tox for transparency and parallelism. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/164
* Fix tox gh actions. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/165
* Fix main gh wf. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/187

### Changed

* Move graph image to subfolder. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/186
* Enable checks workflow on all prs. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/160

## [[4.0.5](https://github.com/flatland-association/flatland-rl/compare/v4.0.4...v4.0.5)] - 2025-03-10

### Added

* 78 Extract performance profiling cli. by @chenkins in [pr[#88](https://github.com/flatland-association/flatland-rl/pull/88)]
* 110 Over- and underpasses (aka. level-free diamond crossings). by @chenkins in [pr[#120](https://github.com/flatland-association/flatland-rl/pull/120)]
* 109 Multi-stop Schedules (w/o alternatives/routing flexibility). by @chenkins in [pr[#124](https://github.com/flatland-association/flatland-rl/pull/124)]

### Fixed

* fix: from attr import attr, attrs, attrib, Factory ImportError: cannot import name 'attrs' from 'attr' by @chenkins
  in [pr[#127](https://github.com/flatland-association/flatland-rl/pull/127)]
* Fix grammar and spelling in comments rail_env py by @SergeCroise in [pr[#130](https://github.com/flatland-association/flatland-rl/pull/130)]
* 118 Add test_lru_cache_problem.py. by @chenkins in [pr[#119](https://github.com/flatland-association/flatland-rl/pull/119)]

### Changed

* 143 Retry for ml tests. by @chenkins in [pr[#146](https://github.com/flatland-association/flatland-rl/pull/146)]
* Enable running notebooks in main workflow by @chenkins in [pr[#144](https://github.com/flatland-association/flatland-rl/pull/144)]
* Use flatland-scenarios instead of data.flatland.cloud for trajectories. by @chenkins in https://github.com/flatland-association/flatland-rl/pull/153

## [[4.0.4](https://github.com/flatland-association/flatland-rl/compare/v4.0.2...v4.0.4)] - 2025-02-18

### Added

* Grid to DiGraph Conversion and Graph Simplification [pr [#90](https://github.com/flatland-association/flatland-rl/pull/90)]
  and [pr [flatland-book#6](https://github.com/flatland-association/flatland-book/pull/6)]
* Policy evaluation and training cli (rllib) [pr [#85](https://github.com/flatland-association/flatland-rl/pull/85)]
    - extract ml dependencies (torch, gym, ray, etc.) to optional dependencies in `pyproject.toml`, new `requirements-ml.txt` and slimmer
      `requirements[-dev].txt`, keep core `gym` free.
    - accordingly, move corresponding code to new `flatland.ml` module
    - accordingly, move corresponding tests to `tests.ml` (tests becomes a Python module)
* Enable redis in ci and run `test_service.ipynb` in ci [pr [#65](https://github.com/flatland-association/flatland-rl/pull/65)]
* Run main workflow daily and allow for manual triggering. Update deprecated gh actions versions,
  see [GitHub Blog](https://github.blog/changelog/2024-03-07-github-actions-all-actions-will-run-on-node20-instead-of-node16-by-default/) [pr [#83](https://github.com/flatland-association/flatland-rl/pull/83)].
* Add `AWS_ENDPOINT_URL` env var to override default S3 endpoint URL in
  `aicrowd_helpers.py` [pr [#112](https://github.com/flatland-association/flatland-rl/pull/112)].
* Add episodes for benchmarking and regression tests [pr [#105](https://github.com/flatland-association/flatland-rl/pull/105)].
* Dump `results.json` (evaluation state) along `results.csv` [pr [#115](https://github.com/flatland-association/flatland-rl/pull/115)].
* Dump evaluation state along results output path. Make test env folder and supported client versions configurable for evaluation
  service. [pr [#115](https://github.com/flatland-association/flatland-rl/pull/115)].
* Policy evaluation and training cli (rllib) [pr [#85](https://github.com/flatland-association/flatland-rl/pull/85)].

### Fixed

* Add flatland-rl [apidocs](https://flatland-association.github.io/flatland-book/apidocs/index.html) back to flatland book
  again [pr [flatland-book#7](https://github.com/flatland-association/flatland-book/pull/7)]
* Fix flapping test malfunctions [pr [#103](https://github.com/flatland-association/flatland-rl/pull/103)]
* Fix `README.md` indefinite article before a vowel sound [pr [#95](https://github.com/flatland-association/flatland-rl/pull/95)]

### Changed

* Bump jinja2 from 3.1.4 to 3.1.5 [pr [#106](https://github.com/flatland-association/flatland-rl/pull/106)]
* Bump tornado from 6.4.1 to 6.4.2. [pr [#93](https://github.com/flatland-association/flatland-rl/pull/93)]
* Bump aiohttp from 3.10.10 to 3.10.11. [pr [#94](https://github.com/flatland-association/flatland-rl/pull/94)]
* Deployment [flatland-book](https://github.com/flatland-association/flatland-book) to GitHub
  Pages [pr [flaland-book#4](https://github.com/flatland-association/flatland-book/pull/4)]
  and [pr [flatland-book#5](https://github.com/flatland-association/flatland-book/pull/5)]
  and [pr [#98](https://github.com/flatland-association/flatland-rl/pull/98)]

### Removed

* Use Python >= 3.10 (drop support for deprecated python 3.8 eol 2024-10-07, see https://devguide.python.org/versions/). Move ml dependencies from core
  dependencies to optional ml dependencies [pr [#84](https://github.com/flatland-association/flatland-rl/pull/84)].
* Remove images folder. Images not referenced in documentation any more. Remove skipped test (fails tested
  locally) [pr [#82](https://github.com/flatland-association/flatland-rl/pull/82)].
* Rendering folder is not used. Descriptions in txt file are also contained in
  `examples/misc/generate_video/video_generation.md` [pr [#81](https://github.com/flatland-association/flatland-rl/pull/81)].
* Cleanup scripts folder to contain only scripts to be run with `make` [pr [#80](https://github.com/flatland-association/flatland-rl/pull/80)].
* Remove `flatland.action_plan` module as obsolete [pr [#79](https://github.com/flatland-association/flatland-rl/pull/79)]

## [4.0.3] - 2024-04-23

### Github Action Release failed

Fixed.

## [4.0.2] - 2024-04-23

### Performance improvement

The rail generators (infrastructure) implementation is based on A*. The A* implementation has been improved in terms of calculation time. The main modification
concerns the internal data structure which was widely used in the A* algorithm. The used ordered set is replaced by a heap that allows to fetch the nearest
nodes in O(1) instead of O(n).

More details: https://github.com/flatland-association/flatland-rl/pull/68

## [4.0.1] - 2023-10-30

### Fixed

- Removed dependency on an old version of `gym` which in turn brought in an old version of `pyglet` that caused issues
  on Windows.

## [4.0.0] - 2023-10-27

### Removed

- Dropped support for Python 3.7 because it's end of life.

### Changed

- Improved performance by introducing an LRU cache.
- Drastically improved performance by improving `numpy` usage.
- Updated a lot dependencies.
- Cleaned the project structure.
- First release handled by the [flatland association](https://www.flatland-association.org/)!

### Fixed

- Fixed a lot of bugs :)
- The tests actually pass now.
