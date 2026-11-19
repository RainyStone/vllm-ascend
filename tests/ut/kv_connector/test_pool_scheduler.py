# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import unittest
from types import SimpleNamespace

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import (
    KVPoolScheduler,
)


class TestKVPoolSchedulerBuildConnectorMeta(unittest.TestCase):
    def setUp(self):
        self.scheduler = object.__new__(KVPoolScheduler)
        self.scheduler.kv_role = "kv_consumer"
        self.scheduler.consumer_is_to_put = False
        self.scheduler._request_trackers = {}
        self.scheduler._unfinished_requests = {}
        self.scheduler._unfinished_request_ids = set()
        self.scheduler._preempted_req_ids = set()
        self.scheduler.load_specs = {}

    @staticmethod
    def make_scheduler_output(preempted_req_ids):
        return SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids=preempted_req_ids,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={},
        )

    def test_none_preempted_req_ids(self):
        output = self.make_scheduler_output(None)

        meta = self.scheduler.build_connector_meta(output)

        self.assertEqual(meta.preempted_req_ids, set())
        self.assertEqual(meta.requests, [])

    def test_preempted_req_ids_are_forwarded(self):
        self.scheduler._request_trackers = {"req-0": object()}
        self.scheduler._unfinished_requests = {"req-0": object()}
        output = self.make_scheduler_output({"req-0"})

        meta = self.scheduler.build_connector_meta(output)

        self.assertEqual(meta.preempted_req_ids, {"req-0"})
        self.assertEqual(self.scheduler._request_trackers, {})
        self.assertEqual(self.scheduler._unfinished_requests, {})


if __name__ == "__main__":
    unittest.main()
