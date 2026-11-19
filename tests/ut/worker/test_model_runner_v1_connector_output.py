# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import unittest
from types import SimpleNamespace

from vllm_ascend.worker.model_runner_v1 import NPUModelRunner


class TestFinishedTransferCPSize(unittest.TestCase):
    def setUp(self):
        self.runner = object.__new__(NPUModelRunner)

    def test_none_finished_sets(self):
        output = SimpleNamespace(
            finished_sending=None,
            finished_recving=None,
            req_id_to_cp_size={},
        )

        self.runner._update_cp_size_for_finished_transfers(output)

        self.assertEqual(output.req_id_to_cp_size, {})

    def test_finished_sets_populate_cp_size(self):
        cp_sizes = {"send-0": 2, "recv-0": 4, "recv-1": 8}
        self.runner._get_req_cp_size = cp_sizes.get
        output = SimpleNamespace(
            finished_sending={"send-0"},
            finished_recving={"recv-0", "recv-1"},
            req_id_to_cp_size={},
        )

        self.runner._update_cp_size_for_finished_transfers(output)

        self.assertEqual(output.req_id_to_cp_size, cp_sizes)


if __name__ == "__main__":
    unittest.main()
