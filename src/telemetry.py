"""
telemetry.py - Muestreo del sistema (Jetson) y registro a 1 Hz en telemetria.csv.

Usado por main.py para las pruebas de rendimiento (P-01, P-07, P-08).
Solo lee /proc y /sys: archivos del sistema.

    tele = Telemetry("partes/telemetria.csv", frames_queue, jobs_queue)
    tele.tick(n_frames)      # en cada frame; escribe una fila por segundo
    tele.close()
"""
import time


def _leer(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def sample_sys():
    """RAM unificada (CPU+GPU comparten los 4 GB), RSS del proceso, temperatura maxima y carga GPU (Jetson)."""
    mem = {}
    for line in _leer("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        if v:
            mem[k] = int(v.split()[0]) / 1024.0                   # kB -> MB
    usada = mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)
    rss = 0.0
    for line in _leer("/proc/self/status").splitlines():
        if line.startswith("VmRSS"):
            rss = int(line.split()[1]) / 1024.0
    temps = []                                                    # solo CPU y GPU: otras zonas (PMIC, fan-est) marcan valores fijos
    for i in range(12):
        tipo = _leer(f"/sys/class/thermal/thermal_zone{i}/type").strip().upper()
        if "CPU" in tipo or "GPU" in tipo:
            t = _leer(f"/sys/class/thermal/thermal_zone{i}/temp").strip()
            if t.lstrip("-").isdigit():
                temps.append(int(t) / 1000.0)
    gpu = _leer("/sys/devices/gpu.0/load").strip()                # 0-1000 en Jetson Nano
    return usada, rss, (max(temps) if temps else -1.0), (int(gpu) / 10.0 if gpu.isdigit() else -1.0)


class Telemetry:
    def __init__(self, path, frames, jobs):
        self.f = open(path, "w")
        self.f.write("t_s,frames,fps_1s,cola_frames,cola_placas,ram_usada_mb,rss_proceso_mb,temp_max_c,gpu_pct\n")
        self.frames, self.jobs = frames, jobs
        self.t0 = self.last = time.monotonic()
        self.n_last = 0

    def tick(self, n):
        now = time.monotonic()
        if now - self.last < 1.0:
            return
        usada, rss, temp, gpu = sample_sys()
        fps = (n - self.n_last) / (now - self.last)
        self.f.write(f"{now - self.t0:.1f},{n},{fps:.1f},{self.frames.qsize()},{self.jobs.qsize()},"
                     f"{usada:.0f},{rss:.0f},{temp:.1f},{gpu:.0f}\n")
        self.f.flush()
        self.last, self.n_last = now, n

    def close(self):
        self.f.close()