import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from detect import filter_detections, merge, project, regions, save


class TestDetection(unittest.TestCase):
    def test_tiles(self):
        tiles = list(regions(922, 2048, 800))
        self.assertEqual(tiles[0], (0,0,800,800))
        self.assertEqual(tiles[-1], (122,1248,922,2048))
        self.assertEqual(len(tiles), 6)
        self.assertEqual(list(regions(50,60,800)), [(0,0,50,60)])

    def test_coordinates(self):
        self.assertEqual(project([-3,5,21,51], [20,10,50,60]), [20,15,41,60])
        self.assertIsNone(project([2,4,2,6], [0,0,20,20]))

    def test_overlap(self):
        a = dict(label="a",score=.94,xyxy=[0,0,50,50])
        b = dict(label="a",score=.76,xyxy=[1,1,51,51])
        c = dict(label="a",score=.82,xyxy=[50,0,100,50])
        self.assertEqual(merge([b,a,c]),[a,c])

    def test_roi_before_nms(self):
        outside = dict(label="product", score=.95, xyxy=[0, 0, 50, 50])
        inside = dict(label="product", score=.85, xyxy=[10, 0, 60, 50])
        edge = dict(label="product", score=.75, xyxy=[75, 0, 125, 50])
        found = [outside, inside, edge]
        self.assertEqual(filter_detections(found, None, False), found)
        self.assertEqual(filter_detections(found, None, True), [outside, edge])
        self.assertEqual(filter_detections(found, [35, 25, 100, 50], True), [inside])

    def test_output(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(out=Path(d), image=Path("test.png"),
                                   model="unit-test", threshold=.3, tile=0)
            image = Image.new("RGB",(200,140))
            save(image,[dict(label="test",score=.92,xyxy=[10,20,120,110])],args)
            self.assertEqual(json.loads((args.out/"test_boxes.json").read_text())["count"],1)
            with Image.open(args.out/"test_boxes.jpg") as result:
                self.assertEqual(result.size,image.size)
                self.assertGreater(result.getpixel((10,90))[1],80)
            self.assertEqual(image.getpixel((10,90)), (0,0,0))

class TestShelfSet(unittest.TestCase):
    def test_padding(self):
        from shelfset import decode
        rows = [[.25, 0, .75, 1, .9, 0]]
        self.assertEqual(list(decode(rows,640,1280,.25))[0][0],[0,0,640,1280])
        self.assertEqual(list(decode([[0,.25,1,.75,.9,0]],1280,640,.25))[0][0],[0,0,1280,640])

    def test_reject(self):
        from shelfset import decode
        rows = [[0,0,1,1,.1,0],[0,0,1,1,.9,1],[0,0,float("nan"),1,.9,0]]
        self.assertEqual(list(decode(rows,100,100,.25)),[])

    def test_internal_border(self):
        from shelfset import truncated
        self.assertTrue(truncated([21,5,50,45],(20,0,100,100),(100,100)))
        self.assertFalse(truncated([0,5,50,45],(0,0,100,100),(100,100)))
