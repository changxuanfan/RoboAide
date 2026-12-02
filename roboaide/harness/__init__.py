"""Benchmark harness: task format, grader, episode loop, process isolation, logs and replay.

The top level of this package does not import mujoco: the agent process imports only a few light modules from it (those under agent/).
"""
VERSION = "0.1.0"
RPC_VERSION = 1
