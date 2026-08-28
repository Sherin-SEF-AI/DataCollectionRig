"""Lightweight system metrics for the data-collection app (no tegrastats needed)."""
import os, time, subprocess, threading


class SysMon:
    def __init__(self):
        self._cpu_prev = self._read_cpu()
        self._io_prev = self._read_io()
        self._io_t = time.monotonic()
        self.corr_err = -1            # -1 = not read yet
        self._corr_thread = threading.Thread(target=self._corr_loop, daemon=True)
        self._corr_thread.start()
        self._zones = {}
        for z in sorted(os.listdir("/sys/devices/virtual/thermal")):
            if z.startswith("thermal_zone"):
                try:
                    t = open(f"/sys/devices/virtual/thermal/{z}/type").read().strip()
                    self._zones[t] = f"/sys/devices/virtual/thermal/{z}/temp"
                except OSError:
                    pass

    @staticmethod
    def _read_cpu():
        f = open("/proc/stat").readline().split()
        vals = list(map(int, f[1:8]))
        return sum(vals), vals[3] + vals[4]        # total, idle+iowait

    @staticmethod
    def _read_io():
        for ln in open("/proc/diskstats"):
            p = ln.split()
            if p[2] == "nvme0n1":
                return int(p[9]) * 512             # bytes written
        return 0

    def _corr_loop(self):
        """Count VI corr_err lines INCREMENTALLY.

        The obvious version re-greps the whole boot journal every 10 s; that
        spawns journalctl to scan an ever-growing log while 6 cameras are
        capturing, and the resulting CPU/IO spikes are exactly the kind of
        scheduling jitter that makes the VI drop frames. Query only what is
        new since the last poll and accumulate."""
        base = ["journalctl", "-k", "--no-pager", "-g", "corr_err", "-q"]
        try:
            out = subprocess.run(base + ["-b", "0"], capture_output=True,
                                 text=True, timeout=20).stdout
            self.corr_err = sum(1 for ln in out.splitlines() if "corr_err" in ln)
        except Exception:
            self.corr_err = 0
        last = time.time()
        while True:
            time.sleep(30)
            try:
                since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last - 1))
                out = subprocess.run(base + ["--since", since], capture_output=True,
                                     text=True, timeout=20).stdout
                self.corr_err += sum(1 for ln in out.splitlines() if "corr_err" in ln)
                last = time.time()
            except Exception:
                pass

    def temp(self, name):
        p = self._zones.get(name)
        if not p:
            return 0.0
        try:
            return int(open(p).read()) / 1000.0
        except OSError:
            return 0.0

    def sample(self, data_root):
        tot, idle = self._read_cpu()
        dt, di = tot - self._cpu_prev[0], idle - self._cpu_prev[1]
        self._cpu_prev = (tot, idle)
        cpu = 100.0 * (dt - di) / dt if dt > 0 else 0.0

        now = time.monotonic()
        io = self._read_io()
        wr = (io - self._io_prev) / max(now - self._io_t, 1e-3) / 1e6   # MB/s
        self._io_prev, self._io_t = io, now

        mem = {}
        for ln in open("/proc/meminfo"):
            k, v = ln.split(":")
            mem[k] = int(v.split()[0])
            if len(mem) > 4:
                break
        st = os.statvfs(data_root if os.path.isdir(data_root) else "/")
        return {
            "cpu_pct": round(cpu, 1),
            "mem_used_gb": round((mem["MemTotal"] - mem["MemAvailable"]) / 1e6, 2),
            "mem_total_gb": round(mem["MemTotal"] / 1e6, 1),
            "disk_free_gb": round(st.f_bavail * st.f_frsize / 1e9, 1),
            "write_mbps": round(max(wr, 0.0), 1),
            "temp_cpu": round(self.temp("cpu-thermal"), 1),
            "temp_gpu": round(self.temp("gpu-thermal"), 1),
            "temp_soc": round(self.temp("soc0-thermal"), 1),
            "corr_err": self.corr_err,
        }
