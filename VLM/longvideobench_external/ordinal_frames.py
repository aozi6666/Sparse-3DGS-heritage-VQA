"""Read the exact decoded frame ordinal, independent of seek timestamps."""
import cv2
import numpy as np


def frames_at(path, wanted):
    wanted = set(wanted)
    if not wanted:
        return
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for ordinal in range(max(wanted) + 1):
            if not cap.grab():
                raise IOError(f"{path}: sequential decoding stopped at frame {ordinal}")
            if ordinal in wanted:
                ok, image = cap.retrieve()
                if not ok:
                    raise IOError(f"{path}: failed to retrieve frame {ordinal}")
                yield ordinal, image
    finally:
        cap.release()


class OrdinalReader:
    """VideoCapture subset used by render() and observe(). Cache only selected frames."""

    def __init__(self, path, wanted, scratch):
        self.scratch = scratch
        self.pos = 0
        for index, image in frames_at(path, wanted):
            np.save(self.scratch / f"{index}.npy", image, allow_pickle=False)

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            raise ValueError(prop)
        self.pos = int(value)
        return True

    def read(self):
        image = np.load(self.scratch / f"{self.pos}.npy", allow_pickle=False)
        self.pos += 1
        return True, image

    def get(self, prop):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            raise ValueError(prop)
        return self.pos

    def release(self):
        pass  # TemporaryDirectory owns the per-video files.
