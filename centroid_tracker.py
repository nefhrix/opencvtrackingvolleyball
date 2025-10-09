from collections import OrderedDict
import numpy as np

class CentroidTracker:
    def __init__(self, max_lost=20):
        self.next_object_id = 0
        self.objects = OrderedDict()
        self.lost = OrderedDict()
        self.max_lost = max_lost

    def _register(self, bbox):
        self.objects[self.next_object_id] = bbox
        self.lost[self.next_object_id] = 0
        self.next_object_id += 1

    def _deregister(self, object_id):
        del self.objects[object_id]
        del self.lost[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.lost.keys()):
                self.lost[object_id] += 1
                if self.lost[object_id] > self.max_lost:
                    self._deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(rects):
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for bbox in rects:
                self._register(bbox)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = np.array([
                ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                for bbox in self.objects.values()
            ])

            D = np.linalg.norm(object_centroids[:, np.newaxis] - input_centroids, axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                object_id = object_ids[row]
                self.objects[object_id] = rects[col]
                self.lost[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.lost[object_id] += 1
                if self.lost[object_id] > self.max_lost:
                    self._deregister(object_id)

            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                self._register(rects[col])

        return self.objects
