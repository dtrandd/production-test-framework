# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.

"""
Helpers for SemiAnalysis's AgentX benchmark. The workload itself is
:mod:`production_test_framework.workload.agentx_workload` and its report
:mod:`production_test_framework.reporting.agentx`, beside the other workloads and reports.

* :mod:`~.gpu_economics` -- per-GPU power and cost inputs, from InferenceX, and the metrics
  they derive.
* :mod:`~.power` -- GPU power and activity, server wall power, and vLLM workers' KV cache use,
  sampled during a run.
* :mod:`~.server_metrics` -- each vLLM worker's KV cache usage and transfers, from aiperf's
  server metrics.

Starting the vLLM server it measures is :mod:`production_test_framework.vllm.server`.
"""
