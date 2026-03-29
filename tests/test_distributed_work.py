import unittest


class DistributedWorkTests(unittest.TestCase):
    def test_slices_items_evenly_across_ranks(self):
        from propose.distributed_work import slice_work_items

        items = list(range(10))
        shards = [slice_work_items(items, rank, 3) for rank in range(3)]

        self.assertEqual(shards[0], [0, 3, 6, 9])
        self.assertEqual(shards[1], [1, 4, 7])
        self.assertEqual(shards[2], [2, 5, 8])

    def test_rejects_invalid_rank(self):
        from propose.distributed_work import slice_work_items

        with self.assertRaises(ValueError):
            slice_work_items([1, 2], rank=2, world_size=2)


if __name__ == "__main__":
    unittest.main()
