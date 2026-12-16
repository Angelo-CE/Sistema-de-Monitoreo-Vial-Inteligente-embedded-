
import os


def _env(name, cast=str, default=None):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


def camera_pipeline(width, height):
    sw, sh = (int(x) for x in _env("CSI_SENSOR", str, "1280x720").lower().split("x"))
    fps = _env("CSI_FPS", int, 30)
    props = "sensor-id=0"
    mode = _env("CSI_MODE", int, None)
    if mode is not None:
        props += " sensor-mode=%d" % mode
    exp = _env("CSI_EXP_MS", str, None)
    if exp:
        lo, hi = (float(x) for x in exp.split(","))
        props += ' exposuretimerange="%d %d"' % (int(lo * 1e6), int(hi * 1e6))      # ns
    gain = _env("CSI_GAIN", float, None)
    if gain:
        props += ' gainrange="1 %g"' % gain
    tnr = _env("CSI_TNR", int, None)
    if tnr is not None:
        props += " tnr-mode=%d" % tnr
    ee = _env("CSI_EE", int, None)
    if ee is not None:
        props += " ee-mode=%d" % ee
    return ("nvarguscamerasrc %s ! video/x-raw(memory:NVMM), width=(int)%d, "
            "height=(int)%d, framerate=(fraction)%d/1 ! nvvidconv ! "
            "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! videoconvert ! "
            "video/x-raw, format=(string)BGR ! appsink drop=true max-buffers=1 sync=false"
            % (props, sw, sh, fps, width, height))


def get_gstreamer_pipeline(source, width, height, codec="h264"):
    """Genera el pipeline de GStreamer acelerado por hardware para la Jetson."""
    if source == "camera":
        return camera_pipeline(width, height)
    parse = "h265parse" if codec == "h265" else "h264parse"
    return (
        f"filesrc location={source} ! qtdemux ! {parse} ! "
        "nvv4l2decoder ! nvvidconv ! "
        f"video/x-raw, width=(int){width}, height=(int){height}, format=(string)BGRx ! "
        "videoconvert ! video/x-raw, format=(string)BGR ! appsink drop=false sync=false"
    )