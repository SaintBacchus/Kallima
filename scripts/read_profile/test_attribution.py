import unittest

if __package__:
    from .attribution import attribute
    from .verify import partition
else:
    from attribution import attribute
    from verify import partition


KEY = "ns/docs/segments/000.kseg"
OBJ = dict(size=104, footer_start=80, docs_frame_edges=[5, 11, 17, 24, 30],
           kdvc_edges=[40, 60, 64, 80], entries={"seg_meta.json": [0, 5], "docs.kcol": [5, 30],
           "ft.idx": [30, 35], "vec.idx": [35, 40], "docs_vec.bin": [40, 80]})
RANGE = dict(method="RANGE", status=206, key=KEY, alias=True, size=61, span="bytes=6-66",
             start_ns=0, end_ns=30_000_000, uploaded=0)
LIST = dict(method="LIST", status=200, key="ns/docs/", alias=False, size=9, span=None,
            start_ns=10_000_000, end_ns=40_000_000, uploaded=0)


class Attribution(unittest.TestCase):
    def test_crossing_and_concurrent(self):
        x = attribute([LIST, RANGE], {KEY: OBJ})
        self.assertEqual(x["requests"], 2)
        self.assertEqual(x["methods"], {"RANGE": 1, "LIST": 1})
        self.assertEqual(x["download"], 70)
        self.assertEqual(x["http_union_ns"], 40_000_000)
        self.assertEqual(x["by_class"], dict(docs_header=5, docs_body=13, docs_footer=6,
                         kdvc_header=20, kdvc_slots=4, kdvc_raw=3, control=9,
                         **{"vec.idx": 5, "ft.idx": 5}))
        y = attribute([RANGE, dict(LIST, size=12)], {KEY: OBJ})
        self.assertEqual(y["plan_sha256"], x["plan_sha256"])
        self.assertNotEqual(attribute([RANGE], {KEY: OBJ})["plan_sha256"], x["plan_sha256"])

    def test_full_duplicate_head_and_empty(self):
        self.assertEqual(attribute([], {})["http_union_ns"], 0)
        get = dict(RANGE, status=200, method="GET", span=None, size=104)
        head = dict(get, method="HEAD", size=0)
        x = attribute([get, get, head], {KEY: OBJ})
        self.assertEqual(x["download"], 208)
        self.assertEqual(x["http_union_ns"], 30_000_000)
        self.assertEqual(x["by_class"]["footer"], 48)
        self.assertEqual(x["by_class"]["seg_meta.json"], 10)

    def test_control_and_open_ended(self):
        gen = dict(LIST, key="ns/docs/generation", method="GET", size=26)
        tail = dict(RANGE, start_ns=45_000_000, end_ns=65_000_000, span="bytes=80-", size=24)
        x = attribute([gen, tail], {KEY: OBJ})
        self.assertEqual(x["by_class"], {"control": 26, "footer": 24})
        self.assertEqual(x["http_union_ns"], 50_000_000)

    def test_operation_windows(self):
        first = dict(start_ns=0, end_ns=30_000_000)
        second = dict(start_ns=30_000_000, end_ns=60_000_000)
        self.assertEqual(list(partition([first, second], [RANGE])), [(first, [RANGE]), (second, [])])
        for windows, events in (([first, first], []), ([first, second], [LIST]), ([], [LIST])):
            with self.assertRaises(ValueError):
                list(partition(windows, events))

    def test_reject(self):
        for row in [dict(RANGE, **bad) for bad in (
                dict(span="bytes=45-105"), dict(span="bytes=-61"), dict(status=200),
                dict(alias=False), dict(size=60), dict(uploaded=1))] + [
                dict(LIST, end_ns=29_999_999), dict(LIST, method="PUT"), dict(LIST, status=404),
                dict(LIST, method="GET", key="ns/docs/segments/other.kseg")]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                attribute([row], {KEY: OBJ})
        for stop in (34, 36):
            entries = {**OBJ["entries"], "ft.idx": [30, stop]}
            with self.assertRaises(ValueError):
                attribute([RANGE], {KEY: dict(OBJ, entries=entries)})


if __name__ == "__main__":
    unittest.main()
