"""Render one overlay at a time off the control path. Only the GUI thread presents it."""

from concurrent.futures import ThreadPoolExecutor


class LatestOverlay:
    def __init__(self, render):
        self._render = render
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tcp-overlay")
        self._pending = None
        self._obsolete = False
        self.skipped = 0

    def submit(self, image, result, age_ms, processing_ms):
        # No drawing backlog. A slower renderer may drop images but never
        # delays sensor collection or queues old arm states for presentation.
        if self._pending is not None:
            self.skipped += 1
            return
        self._obsolete = False
        self._pending = self._pool.submit(self._render, image, result, age_ms, processing_ms)

    def invalidate(self):
        self._obsolete = True

    def poll(self):
        if self._pending is None or not self._pending.done():
            return None
        done, self._pending = self._pending, None
        image = done.result()
        return None if self._obsolete else image

    def close(self):
        self._pool.shutdown(wait=True)
        self.poll()
