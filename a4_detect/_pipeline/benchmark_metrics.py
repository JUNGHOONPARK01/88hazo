"""Small, dependency-free wall-clock and NVIDIA device-memory recorder.

VRAM values are sampled device-wide usage, not process allocation or exact peaks.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


def _gpu_sample():
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, '--query-gpu=index,name,memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        rows = []
        for line in result.stdout.splitlines():
            parts = [part.strip() for part in line.split(',')]
            if len(parts) == 4:
                rows.append({'index': int(parts[0]), 'name': parts[1],
                             'used_mib': float(parts[2]), 'total_mib': float(parts[3])})
        return rows or None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class _GpuMonitor:
    def __init__(self):
        self.stop_event = threading.Event()
        self.peaks = {}
        self.samples = 0
        self.thread = None

    def start(self):
        if shutil.which('nvidia-smi'):
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            rows = _gpu_sample()
            if rows:
                self.samples += 1
                for row in rows:
                    key = row['index']
                    previous = self.peaks.get(key)
                    if previous is None or previous['used_mib'] < row['used_mib']:
                        self.peaks[key] = row
            if self.stop_event.wait(1.0):
                break

    def finish(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=3)
        return {'available': bool(self.samples), 'sample_count': self.samples,
                'sampling_interval_seconds': 1.0,
                'scope': 'whole GPU device, includes other processes; sampled peak only',
                'peak_used_mib': max((r['used_mib'] for r in self.peaks.values()), default=None),
                'devices': list(self.peaks.values())}


class Meter:
    def __init__(self, path, settings=None):
        self.path = Path(path)
        self.data = {
            'schema_version': 1,
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'clock': 'time.perf_counter; wall time; GPU polling teardown excluded',
            'settings': dict(settings or {}),
            'environment': {'python': sys.version, 'executable': sys.executable,
                            'platform': platform.platform()},
            'stages': [],
        }
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + '.tmp')
        temp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        temp.replace(self.path)

    @contextmanager
    def stage(self, name, device='cpu'):
        record = {'name': name, 'device': device, 'status': 'running',
                  'started_utc': datetime.now(timezone.utc).isoformat()}
        self.data['stages'].append(record)
        self.save()
        monitor = _GpuMonitor()
        monitor.start()
        started = time.perf_counter()
        try:
            yield record
        except BaseException as exc:
            record['status'] = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise
        else:
            record['status'] = 'ok'
        finally:
            record['wall_seconds'] = time.perf_counter() - started
            record['gpu_memory'] = monitor.finish()
            self.save()
