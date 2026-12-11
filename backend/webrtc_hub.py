"""Turn the latest JPEG frame into a WebRTC video track."""

import asyncio
import sys
import threading
import time
from fractions import Fraction

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import cv2
import numpy as np

try:
    import aioice.ice as _aioice

    def _local_addresses(use_ipv4, use_ipv6):
        # The browser does not offer 127.0.0.1, so the camera side must
        # advertise the same LAN addresses the page gathers.
        addrs = []
        if use_ipv4:
            try:
                import ifaddr
                for adapter in ifaddr.get_adapters():
                    for ip in adapter.ips:
                        if isinstance(ip.ip, str) and ip.ip not in addrs:
                            addrs.append(ip.ip)
            except Exception:
                pass
            if '127.0.0.1' not in addrs:
                addrs.insert(0, '127.0.0.1')
        return addrs

    _aioice.get_host_addresses = _local_addresses
except Exception:
    pass

try:
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
    from av import VideoFrame
    AIORTC_OK = True
    AIORTC_ERROR = ''
except Exception as exc:
    AIORTC_OK = False
    AIORTC_ERROR = str(exc)
    VideoStreamTrack = object


class LatestJpegTrack(VideoStreamTrack):
    def __init__(self, get_jpeg):
        super().__init__()
        self.get_jpeg = get_jpeg
        self._start = None
        self._timestamp = 0
        self._last_packet = None
        self._last_image = None

    async def recv(self):
        if not AIORTC_OK:
            raise RuntimeError(AIORTC_ERROR or 'aiortc is not installed')
        now = time.time()
        if self._start is None:
            self._start = now
            self._timestamp = 0
        else:
            self._timestamp += 7500  # 12 fps at a 90 kHz clock
            lag = now - (self._start + self._timestamp / 90000)
            if lag > 0.15:
                # A slow frame must not pile up. Show the newest picture now.
                self._start = now
                self._timestamp = 0
            else:
                wait = (self._start + self._timestamp / 90000) - now
                if wait > 0:
                    await asyncio.sleep(wait)
        data = None
        try:
            data = self.get_jpeg()
        except Exception:
            data = None
        if data and data != self._last_packet:
            decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is not None:
                self._last_image = decoded
                self._last_packet = data
        img = self._last_image
        if img is None:
            img = np.zeros((480, 854, 3), dtype=np.uint8)
        frame = VideoFrame.from_ndarray(img, format='bgr24')
        frame.pts = self._timestamp
        frame.time_base = Fraction(1, 90000)
        return frame

    def stop(self):
        try:
            super().stop()
        except Exception:
            pass


class WebRTCHub:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.pcs = set()
        threading.Thread(target=self.loop.run_forever, name='webrtc', daemon=True).start()

    def offer(self, sdp, get_jpeg):
        if not AIORTC_OK:
            raise RuntimeError(AIORTC_ERROR or 'aiortc is not installed')
        fut = asyncio.run_coroutine_threadsafe(self._offer(sdp, get_jpeg), self.loop)
        return fut.result(timeout=12)

    async def _offer(self, sdp, get_jpeg):
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self.pcs.add(pc)

        @pc.on('connectionstatechange')
        async def on_state():
            if pc.connectionState in ('failed', 'closed', 'disconnected'):
                await pc.close()
                self.pcs.discard(pc)

        pc.addTrack(LatestJpegTrack(get_jpeg))
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type='offer'))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        return {'sdp': pc.localDescription.sdp, 'type': pc.localDescription.type}
