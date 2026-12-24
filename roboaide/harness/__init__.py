"""Benchmark harness: task format, episode loop, process isolation, recording and recovery.

The top level of this package does not import mujoco: the agent process imports only a few light modules from it (those under agent/).
"""
VERSION = "0.4.6"
RPC_VERSION = 1
