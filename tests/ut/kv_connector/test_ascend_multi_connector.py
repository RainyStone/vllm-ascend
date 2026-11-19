# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import sys
import types
import unittest
from unittest.mock import MagicMock

fake_engine = types.ModuleType("mooncake.engine")
fake_engine.TransferEngine = MagicMock()
sys.modules["mooncake.engine"] = fake_engine

from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import (  # noqa: E402
    AscendMultiConnector,
)


class TestAscendMultiConnectorUpdateStateAfterAlloc(unittest.TestCase):
    def setUp(self):
        self.connector = object.__new__(AscendMultiConnector)
        self.store_connector = MagicMock()
        self.mooncake_connector = MagicMock()
        self.connector._connectors = [
            self.store_connector,
            self.mooncake_connector,
        ]
        self.connector._requests_to_connector = {"req-0": 1}
        self.request = MagicMock()
        self.request.request_id = "req-0"

    def test_single_kv_cache_blocks(self):
        blocks = MagicMock()
        empty_blocks = MagicMock()
        blocks.new_empty.return_value = empty_blocks

        self.connector.update_state_after_alloc(self.request, blocks, 16)

        self.store_connector.update_state_after_alloc.assert_called_once_with(
            self.request, empty_blocks, 0
        )
        self.mooncake_connector.update_state_after_alloc.assert_called_once_with(
            self.request, blocks, 16
        )

    def test_cross_dp_kv_cache_blocks_preserve_all_ranks(self):
        blocks = [MagicMock(), MagicMock()]
        empty_blocks = [MagicMock(), MagicMock()]
        for block, empty_block in zip(blocks, empty_blocks):
            block.new_empty.return_value = empty_block

        self.connector.update_state_after_alloc(self.request, blocks, 16)

        self.store_connector.update_state_after_alloc.assert_called_once_with(
            self.request, empty_blocks, 0
        )
        self.mooncake_connector.update_state_after_alloc.assert_called_once_with(
            self.request, blocks, 16
        )
        for block in blocks:
            block.new_empty.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
