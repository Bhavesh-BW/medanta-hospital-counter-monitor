"""Harley's — Counter & Queue Monitoring System.

Real-time continuous multi-camera analysis for Harley's bakery counters:
1. Live Person Detection & Tracking (YOLO11 COCO class 0 with IoU + Centroid dwell tracking).
2. Dynamic Dual-Zone Spatial Logic:
   - Staff / Cashier Zone: Staff presence tracking.
   - Customer / Queue Zone: Queue length & dwell wait time estimation.
3. Automated Unattended Counter Detection:
   - Triggers when patients/customers are waiting at the counter but no staff is in the staff zone for > threshold (e.g. 60s).
4. Real-time In-UI Zone Control:
   - Allows users to adjust and re-draw staff and queue zones directly in the UI.
   - Dynamically updates the running AI engine in real time without restart.
5. Live Periodic Trend Analytics Engine:
   - Continuously samples and persists live queue count and wait durations for real time-series graphing.
6. Unified Single-Port Hosting:
   - Serves REST APIs, live MJPEG video feeds, snapshot frames for zone editing, and production React UI.
"""

import base64
import collections
import json
import os
import pathlib
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

# Constrain OpenMP/BLAS threads to prevent CPU spikes across 32 cores
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['VECLIB_MAXIMUM_THREADS'] = '2'
os.environ['NUMEXPR_NUM_THREADS'] = '2'
os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp|fflags;nobuffer|max_delay;500000')
import cv2

SEATING_DIR = Path(__file__).resolve().parents[2] / 'medanta-hospital-unified-portal' / 'seating'
if str(SEATING_DIR) not in sys.path:
    sys.path.insert(0, str(SEATING_DIR))
from customer_book import CustomerBook, consider, face_is_clear
import numpy as np
import torch
from ultralytics import YOLO
from webrtc_hub import WebRTCHub
cv2.setNumThreads(2)
try:
    torch.set_num_threads(2)
except Exception:
    pass

try:
    from helpers.anger_detector import CustomerAngerDetector
except ImportError:
    from backend.helpers.anger_detector import CustomerAngerDetector

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = ROOT / 'models'
DIST_DIR = ROOT / 'dist'
VIDEOS_DIR = ROOT / 'videos'
LIVE_DB_PATH = os.environ.get('COUNTER_MONITOR_DB', str(ROOT / 'counter_monitor.db'))
DEMO_DB_PATH = str(ROOT / 'counter_monitor_demo.db')
RECORDINGS_DIR = ROOT / "recordings"
if not RECORDINGS_DIR.exists():
    RECORDINGS_DIR = Path(r"d:\Python Projects\recordings")

def get_playlist(path_or_dir):
    if not path_or_dir:
        return []
    p = str(path_or_dir)
    if os.path.isdir(p):
        files = sorted([
            os.path.join(p, f) for f in os.listdir(p)
            if f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.ts'))
        ])
        if files:
            return files
    if not os.path.exists(p) and os.path.isdir(os.path.dirname(p)):
        parent = os.path.dirname(p)
        prefix = os.path.basename(p)
        matched = sorted([
            os.path.join(parent, f) for f in os.listdir(parent)
            if f.lower().startswith(prefix.lower()) and f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.ts'))
        ])
        if matched:
            return matched
    if os.path.isfile(p):
        return [p]
    return [p]

DEMO_COUNTER_RECORDINGS = {
    'recep1': str(RECORDINGS_DIR / "reception1"),
    'recep2': str(RECORDINGS_DIR / "reception2"),
    'reception1': str(RECORDINGS_DIR / "reception1"),
    'reception2': str(RECORDINGS_DIR / "reception2"),
}
MODE_STATE_FILE = ROOT / "feed_mode.json"
CURRENT_FEED_MODE = 'live'
if os.path.exists(MODE_STATE_FILE):
    try:
        with open(MODE_STATE_FILE, 'r') as fp:
            CURRENT_FEED_MODE = json.load(fp).get('mode', 'live')
    except Exception:
        pass

DB_PATH = DEMO_DB_PATH if CURRENT_FEED_MODE == 'demo' else LIVE_DB_PATH
RTSP_BASE = os.environ.get('RTSP_BASE', 'rtsp://124.123.89.162:31554/live')
CUSTOMER_CAMERAS = [
    {'id': 'cash_counter_top', 'name': 'Cash counter top', 'url': f'{RTSP_BASE}/cash_counter_top'},
    {'id': 'cash_counter_FR', 'name': 'Cash counter front right', 'url': f'{RTSP_BASE}/cash_counter_FR'},
    {'id': 'cash_counter_FL', 'name': 'Cash counter front left', 'url': f'{RTSP_BASE}/cash_counter_FL'},
]
DEVICE = os.environ.get('DEVICE', 'cuda:0' if torch.cuda.is_available() else ('mps' if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 'cpu'))

# ── Stream Source Flag ─────────────────────────────────────────────────────────
# Set USE_VIDEO_FALLBACK = True  → use local video file from backend/videos/
# Set USE_VIDEO_FALLBACK = False → use live RTSP stream
USE_VIDEO_FALLBACK = os.environ.get('USE_VIDEO_FALLBACK', 'False').lower() in ('true', '1', 'yes')

# Video file to use when USE_VIDEO_FALLBACK is True.
# Each counter can have its own file; if not found, falls back to this default.
VIDEO_FALLBACK_FILE = 'reception1_20261102_181753_60s.mp4'

# ── Mobile Phone & Customer Agitation Detection Configuration ─────────────────
# Active phone detection model in backend/models/ (change here or set PHONE_MODEL_FILE env var)
# Available models in backend/models/: 'best_v3.pt' (5-class), 'best_v2.pt', 'best.pt' (2-class)
PHONE_MODEL_FILE = os.environ.get('PHONE_MODEL_FILE', 'best_v3.pt')
# Restrict phone detection to staff zone polygon (True = ignore queue/lobby/visitors)
PHONE_DETECTION_STAFF_ZONE_ONLY = os.environ.get('PHONE_DETECTION_STAFF_ZONE_ONLY', 'True').lower() in ('true', '1', 'yes')
# Confidence threshold for using_phone class (0.25 ensures robust staff phone usage detection without clipping true positives)
PHONE_CONFIDENCE_THRESHOLD = float(os.environ.get('PHONE_CONFIDENCE_THRESHOLD', '0.25'))
# Minimum confidence for the 'mobile' object class when cross-verifying a using_phone trigger
MOBILE_OBJECT_CONFIDENCE_THRESHOLD = float(os.environ.get('MOBILE_OBJECT_CONFIDENCE_THRESHOLD', '0.20'))
# Adaptive inference sizing & frame cadence for smooth CPU playback while keeping full resolution on GPU
PHONE_DETECTION_IMGSZ = int(os.environ.get('PHONE_DETECTION_IMGSZ', '1280' if 'cuda' in str(DEVICE) else '640'))
PHONE_SCAN_INTERVAL = max(1, int(os.environ.get('PHONE_SCAN_INTERVAL', '4' if 'cuda' in str(DEVICE) else '10')))
PERSON_SCAN_INTERVAL = max(1, int(os.environ.get('PERSON_SCAN_INTERVAL', '1' if 'cuda' in str(DEVICE) else '3')))
ANGER_SCAN_INTERVAL = max(1, int(os.environ.get('ANGER_SCAN_INTERVAL', '6' if 'cuda' in str(DEVICE) else '12')))

# ── Customer Anger & Agitation Detection Configuration ────────────────────────
# Restrict emotion detection strictly to customer queue zone (True)
ANGER_DETECTION_CUSTOMER_ZONE_ONLY = os.environ.get('ANGER_DETECTION_CUSTOMER_ZONE_ONLY', 'True').lower() in ('true', '1', 'yes')
# Pluggable toggle for customer anger detection
ENABLE_ANGER_DETECTION = os.environ.get('ENABLE_ANGER_DETECTION', 'True').lower() in ('true', '1', 'yes')
# Confidence threshold for customer anger & agitation (0.55 high threshold to prevent neutral face misclassifications)
ANGER_THRESHOLD = float(os.environ.get('ANGER_THRESHOLD', os.environ.get('ANGER_CONFIDENCE_THRESHOLD', '0.55')))
ANGER_CONFIDENCE_THRESHOLD = ANGER_THRESHOLD
# A face in the queue that matches an enrolled employee is staff, not a waiting customer.
EMPLOYEE_FACE_SIM = float(os.environ.get('EMPLOYEE_FACE_SIM', '0.42'))
EMPLOYEE_SCAN_INTERVAL = max(1, int(os.environ.get('EMPLOYEE_SCAN_INTERVAL', '6' if 'cuda' in str(DEVICE) else '8')))
ATTENDANCE_BACKEND = pathlib.Path(os.environ.get(
    'ATTENDANCE_BACKEND',
    str(ROOT.parent.parent / 'medanta-hospital-attendance' / 'backend'),
))
ATTENDANCE_DB = os.environ.get('FACE_TRACKER_DB', str(ATTENDANCE_BACKEND / 'face_tracker.db'))
ATTENDANCE_MODELS = ATTENDANCE_BACKEND / 'models'
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
# Emotion classes for AffectNet-7 DDAMFN model
EMOTION_LABELS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"]
COLOR_ANGER = (40, 40, 240)          # Red for customer anger
# ──────────────────────────────────────────────────────────────────────────────

MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
}

# Colors (BGR)
COLOR_STAFF = (235, 175, 40)          # Cyan
COLOR_QUEUE = (40, 210, 245)          # Amber
COLOR_UNATTENDED = (40, 40, 240)      # Red
COLOR_NORMAL = (60, 200, 60)          # Green
COLOR_AWAY = (40, 180, 240)           # Orange
COLOR_BG_DARK = (20, 22, 28)
COLOR_PHONE = (235, 52, 198)          # Magenta / Pink for mobile phone usage

DEFAULT_INITIAL_COUNTERS = []


def format_ist_time(epoch_ms, fmt='%I:%M:%S %p'):
    dt = time.gmtime(epoch_ms / 1000.0 + 5.5 * 3600)
    return time.strftime(fmt, dt)


def format_ist_short(epoch_ms):
    dt = time.gmtime(epoch_ms / 1000.0 + 5.5 * 3600)
    h12 = dt.tm_hour % 12 or 12
    ampm = "AM" if dt.tm_hour < 12 else "PM"
    return f"{h12:02d}:{dt.tm_min:02d} {ampm}"


def _get_time_window(time_range):
    now = time.time()
    now_sec = int(now)
    ist_offset_sec = int(5.5 * 3600)
    seconds_today_in_ist = (now_sec + ist_offset_sec) % 86400
    start_today = (now_sec - seconds_today_in_ist) * 1000
    end_today = int(now * 1000)

    if time_range == 'today':
        return start_today, end_today
    elif time_range == 'yesterday':
        start_yesterday = start_today - (86400 * 1000)
        end_yesterday = start_today - 1
        return start_yesterday, end_yesterday
    elif time_range == '3days':
        return start_today - (3 * 86400 * 1000), end_today
    elif time_range == '7days':
        return start_today - (7 * 86400 * 1000), end_today
    elif time_range == 'all':
        return 0, end_today
    else:
        return start_today, end_today


# ── SQLite Database Storage ──────────────────────────────────────────────────
class Store:
    def __init__(self, path):
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.lock = threading.RLock()
        with self.lock:
            # Counters configuration table
            self.db.execute('''
                CREATE TABLE IF NOT EXISTS counters_config (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    role TEXT DEFAULT 'counter',
                    active INTEGER DEFAULT 1,
                    capacity_threshold INTEGER DEFAULT 5,
                    unattended_seconds INTEGER DEFAULT 60,
                    service_time_mins REAL DEFAULT 2.5,
                    staff_zone TEXT NOT NULL,
                    queue_zone TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    monitoring_start TEXT DEFAULT '09:00',
                    monitoring_end TEXT DEFAULT '17:00',
                    is_24_7 INTEGER DEFAULT 0,
                    phone_staff_only INTEGER DEFAULT 1
                )
            ''')
            # Column migrations for existing databases
            for col, col_def in [
                ('monitoring_start', "TEXT DEFAULT '09:00'"),
                ('monitoring_end', "TEXT DEFAULT '17:00'"),
                ('is_24_7', "INTEGER DEFAULT 0"),
                ('phone_staff_only', "INTEGER DEFAULT 1"),
            ]:
                try:
                    self.db.execute(f"ALTER TABLE counters_config ADD COLUMN {col} {col_def}")
                except Exception:
                    pass
            # Events audit log table (telemetry + incident snapshots)
            self.db.execute('''
                CREATE TABLE IF NOT EXISTS counter_events (
                    id TEXT PRIMARY KEY,
                    timestamp INTEGER NOT NULL,
                    counter_id TEXT NOT NULL,
                    counter_name TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    queue_length INTEGER NOT NULL,
                    avg_wait_seconds REAL NOT NULL,
                    staff_present INTEGER NOT NULL,
                    unattended_seconds INTEGER DEFAULT 0,
                    details TEXT NOT NULL,
                    photo BLOB,
                    crop_photo BLOB
                )
            ''')
            for col, col_def in [
                ('photo', "BLOB"),
                ('crop_photo', "BLOB"),
            ]:
                try:
                    self.db.execute(f"ALTER TABLE counter_events ADD COLUMN {col} {col_def}")
                except Exception:
                    pass
            # Live trend time-series table
            self.db.execute('''
                CREATE TABLE IF NOT EXISTS counter_trends (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER NOT NULL,
                    counter_id TEXT NOT NULL,
                    queue_length INTEGER NOT NULL,
                    avg_wait_seconds REAL NOT NULL,
                    est_wait_mins REAL NOT NULL,
                    staff_present INTEGER NOT NULL
                )
            ''')
            self.db.execute('CREATE INDEX IF NOT EXISTS idx_events_ts ON counter_events (timestamp DESC)')
            self.db.execute('CREATE INDEX IF NOT EXISTS idx_events_counter ON counter_events (counter_id, timestamp DESC)')
            self.db.execute('CREATE INDEX IF NOT EXISTS idx_trends_counter_ts ON counter_trends (counter_id, timestamp ASC)')
            self.db.commit()
            if len(self.get_counters()) == 0:
                for c in DEFAULT_INITIAL_COUNTERS:
                    self.save_counter(c)

    def record_trend_sample(self, counter_id, queue_length, avg_wait_seconds, est_wait_mins, staff_present):
        with self.lock:
            ts = int(time.time() * 1000)
            self.db.execute('''
                INSERT INTO counter_trends (timestamp, counter_id, queue_length, avg_wait_seconds, est_wait_mins, staff_present)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (ts, counter_id, int(queue_length), float(avg_wait_seconds), float(est_wait_mins), 1 if staff_present else 0))
            self.db.execute('DELETE FROM counter_trends WHERE id NOT IN (SELECT id FROM counter_trends ORDER BY id DESC LIMIT 5000)')
            self.db.commit()

    def get_trends(self, counter_id=None, limit=50, time_range='today'):
        with self.lock:
            cur = self.db.cursor()
            start_ts, end_ts = _get_time_window(time_range)
            if counter_id and counter_id != 'all':
                cur.execute('''
                    SELECT timestamp, counter_id, queue_length, avg_wait_seconds, est_wait_mins, staff_present
                    FROM counter_trends
                    WHERE counter_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp DESC LIMIT ?
                ''', (counter_id, start_ts, end_ts, limit))
            else:
                cur.execute('''
                    SELECT timestamp, counter_id, queue_length, avg_wait_seconds, est_wait_mins, staff_present
                    FROM counter_trends
                    WHERE timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp DESC LIMIT ?
                ''', (start_ts, end_ts, limit * 2))
            rows = cur.fetchall()
            rows.reverse()
            points = []
            for r in rows:
                points.append({
                    'timestamp': r[0],
                    'time': format_ist_short(r[0]),
                    'short_time': format_ist_short(r[0]),
                    'full_time': format_ist_time(r[0]),
                    'date': format_ist_time(r[0], '%d %b'),
                    'counter_id': r[1],
                    'queue': r[2],
                    'avg_wait_sec': r[3],
                    'est_wait_mins': r[4],
                    'staff_present': bool(r[5])
                })
            return points

    def get_hourly_rush(self, counter_id=None, time_range='today'):
        with self.lock:
            cur = self.db.cursor()
            start_ts, end_ts = _get_time_window(time_range)
            if counter_id and counter_id != 'all':
                cur.execute('''
                    SELECT timestamp, queue_length, est_wait_mins, staff_present
                    FROM counter_trends
                    WHERE counter_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp ASC
                ''', (counter_id, start_ts, end_ts))
            else:
                cur.execute('''
                    SELECT timestamp, queue_length, est_wait_mins, staff_present
                    FROM counter_trends
                    WHERE timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp ASC
                ''', (start_ts, end_ts))
            rows = cur.fetchall()

            # Group by hour in IST (+5:30)
            ist_offset_ms = int(5.5 * 3600 * 1000)
            hourly_map = {}
            for r in rows:
                ts_ist = r[0] + ist_offset_ms
                dt = time.gmtime(ts_ist / 1000)
                hour_key = f"{dt.tm_year}-{dt.tm_mon:02d}-{dt.tm_mday:02d} {dt.tm_hour:02d}:00"
                h_12 = dt.tm_hour % 12 or 12
                ampm = "AM" if dt.tm_hour < 12 else "PM"
                hour_label = f"{h_12:02d} {ampm}"

                if hour_key not in hourly_map:
                    hourly_map[hour_key] = {
                        'hour_key': hour_key,
                        'hour_label': hour_label,
                        'hour_num': dt.tm_hour,
                        'date_label': f"{dt.tm_mday:02d} {time.strftime('%b', dt)}",
                        'samples': 0,
                        'total_queue': 0,
                        'max_queue': 0,
                        'total_wait': 0.0,
                        'staff_samples': 0
                    }
                h_entry = hourly_map[hour_key]
                h_entry['samples'] += 1
                q = r[1]
                w = r[2]
                h_entry['total_queue'] += q
                if q > h_entry['max_queue']:
                    h_entry['max_queue'] = q
                h_entry['total_wait'] += w
                if r[3]:
                    h_entry['staff_samples'] += 1

            # When time_range is 'today', populate all operational hours of the day (08 AM to current hour / 10 PM)
            if time_range == 'today':
                now_ist_ts = int(time.time() * 1000) + ist_offset_ms
                now_dt = time.gmtime(now_ist_ts / 1000)
                cur_y, cur_m, cur_d = now_dt.tm_year, now_dt.tm_mon, now_dt.tm_mday
                d_label = f"{cur_d:02d} {time.strftime('%b', now_dt)}"
                max_h = max(now_dt.tm_hour, 22)
                for h in range(8, max_h + 1):
                    h_key = f"{cur_y}-{cur_m:02d}-{cur_d:02d} {h:02d}:00"
                    h_12 = h % 12 or 12
                    ampm = "AM" if h < 12 else "PM"
                    h_lbl = f"{h_12:02d} {ampm}"
                    if h_key not in hourly_map:
                        hourly_map[h_key] = {
                            'hour_key': h_key,
                            'hour_label': h_lbl,
                            'hour_num': h,
                            'date_label': d_label,
                            'samples': 0,
                            'total_queue': 0,
                            'max_queue': 0,
                            'total_wait': 0.0,
                            'staff_samples': 0
                        }

            hours_list = []
            for k in sorted(hourly_map.keys()):
                entry = hourly_map[k]
                n = max(1, entry['samples'])
                avg_q = round(entry['total_queue'] / n, 1)
                avg_w = round(entry['total_wait'] / n, 1)
                staff_pct = round((entry['staff_samples'] / n) * 100, 1)
                hours_list.append({
                    'hour_key': entry['hour_key'],
                    'hour_label': entry['hour_label'],
                    'date_label': entry['date_label'],
                    'avg_queue': avg_q,
                    'max_queue': entry['max_queue'],
                    'avg_wait_mins': avg_w,
                    'staff_percentage': staff_pct,
                    'is_busy': avg_q >= 3 or entry['max_queue'] >= 5
                })

            peak_hour = None
            if hours_list:
                peak_hour = max(hours_list, key=lambda x: (x['max_queue'], x['avg_wait_mins']))

            return {
                'hours': hours_list,
                'peak_hour': peak_hour
            }

    def get_counters(self):
        with self.lock:
            cur = self.db.cursor()
            cur.execute('SELECT id, name, stream, role, active, capacity_threshold, unattended_seconds, service_time_mins, staff_zone, queue_zone, updated_at, monitoring_start, monitoring_end, is_24_7, phone_staff_only FROM counters_config WHERE active = 1 ORDER BY id')
            rows = cur.fetchall()
            counters = []
            for r in rows:
                counters.append({
                    'id': r[0],
                    'name': r[1],
                    'stream': r[2],
                    'role': r[3],
                    'active': bool(r[4]),
                    'capacity_threshold': r[5],
                    'unattended_seconds': r[6],
                    'service_time_mins': r[7],
                    'staff_zone': json.loads(r[8]),
                    'queue_zone': json.loads(r[9]),
                    'updated_at': r[10],
                    'monitoring_start': r[11] if len(r) > 11 and r[11] else '09:00',
                    'monitoring_end': r[12] if len(r) > 12 and r[12] else '17:00',
                    'is_24_7': bool(r[13]) if len(r) > 13 and r[13] is not None else False,
                    'phone_staff_only': bool(r[14]) if len(r) > 14 and r[14] is not None else True
                })
            return counters

    def save_counter(self, c):
        with self.lock:
            self.db.execute('''
                INSERT INTO counters_config (id, name, stream, role, active, capacity_threshold, unattended_seconds, service_time_mins, staff_zone, queue_zone, updated_at, monitoring_start, monitoring_end, is_24_7, phone_staff_only)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    stream=excluded.stream,
                    role=excluded.role,
                    active=excluded.active,
                    capacity_threshold=excluded.capacity_threshold,
                    unattended_seconds=excluded.unattended_seconds,
                    service_time_mins=excluded.service_time_mins,
                    staff_zone=excluded.staff_zone,
                    queue_zone=excluded.queue_zone,
                    updated_at=excluded.updated_at,
                    monitoring_start=excluded.monitoring_start,
                    monitoring_end=excluded.monitoring_end,
                    is_24_7=excluded.is_24_7,
                    phone_staff_only=excluded.phone_staff_only
            ''', (
                c['id'], c['name'], c['stream'], c.get('role', 'counter'),
                1 if c.get('active', True) else 0,
                int(c.get('capacity_threshold', 5)),
                int(c.get('unattended_seconds', 60)),
                float(c.get('service_time_mins', 2.5)),
                json.dumps(c['staff_zone']),
                json.dumps(c['queue_zone']),
                int(time.time() * 1000),
                c.get('monitoring_start', '09:00'),
                c.get('monitoring_end', '17:00'),
                1 if c.get('is_24_7', False) else 0,
                1 if c.get('phone_staff_only', True) else 0
            ))
            self.db.commit()

    def delete_counter(self, counter_id):
        with self.lock:
            self.db.execute('UPDATE counters_config SET active = 0 WHERE id = ?', (counter_id,))
            self.db.commit()

    def log_event(self, event):
        with self.lock:
            self.db.execute('''
                INSERT INTO counter_events (id, timestamp, counter_id, counter_name, event_type, severity, queue_length, avg_wait_seconds, staff_present, unattended_seconds, details, photo, crop_photo)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                str(uuid.uuid4()),
                int(event.get('timestamp', time.time() * 1000)),
                event['counter_id'],
                event['counter_name'],
                event['event_type'],
                event['severity'],
                int(event.get('queue_length', 0)),
                float(event.get('avg_wait_seconds', 0.0)),
                1 if event.get('staff_present', False) else 0,
                int(event.get('unattended_seconds', 0)),
                event.get('details', ''),
                event.get('photo'),
                event.get('crop_photo')
            ))
            self.db.execute('DELETE FROM counter_events WHERE id NOT IN (SELECT id FROM counter_events ORDER BY timestamp DESC LIMIT 2000)')
            self.db.commit()

    def get_event_photo(self, event_id, kind='photo'):
        col = 'crop_photo' if kind == 'crop' else 'photo'
        with self.lock:
            cur = self.db.cursor()
            cur.execute(f'SELECT {col} FROM counter_events WHERE id = ?', (event_id,))
            row = cur.fetchone()
            return row[0] if row and row[0] else None

    def clear_events(self, counter_id=None):
        with self.lock:
            if counter_id:
                self.db.execute('DELETE FROM counter_events WHERE counter_id = ?', (counter_id,))
            else:
                self.db.execute('DELETE FROM counter_events')
            self.db.commit()

    def get_kpi_stats(self, counter_id=None, time_range='today'):
        with self.lock:
            cur = self.db.cursor()
            start_ts, end_ts = _get_time_window(time_range)

            # Max queue from trends
            if counter_id and counter_id != 'all':
                cur.execute('''
                    SELECT queue_length, timestamp
                    FROM counter_trends
                    WHERE counter_id = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY queue_length DESC, timestamp DESC LIMIT 1
                ''', (counter_id, start_ts, end_ts))
            else:
                cur.execute('''
                    SELECT queue_length, timestamp
                    FROM counter_trends
                    WHERE timestamp >= ? AND timestamp <= ?
                    ORDER BY queue_length DESC, timestamp DESC LIMIT 1
                ''', (start_ts, end_ts))
            row = cur.fetchone()
            if row and row[0] is not None:
                max_q = row[0]
                peak_time = format_ist_short(row[1])
            else:
                max_q = 0
                peak_time = '--'

            # Historical averages
            if counter_id and counter_id != 'all':
                cur.execute('''
                    SELECT AVG(est_wait_mins), AVG(queue_length)
                    FROM counter_trends
                    WHERE counter_id = ? AND timestamp >= ? AND timestamp <= ?
                ''', (counter_id, start_ts, end_ts))
            else:
                cur.execute('''
                    SELECT AVG(est_wait_mins), AVG(queue_length)
                    FROM counter_trends
                    WHERE timestamp >= ? AND timestamp <= ?
                ''', (start_ts, end_ts))
            row_avg = cur.fetchone()
            hist_wait = round(row_avg[0], 1) if (row_avg and row_avg[0] is not None) else 0.0
            hist_q = round(row_avg[1], 1) if (row_avg and row_avg[1] is not None) else 0.0

            # Count of alerts / unattended
            if counter_id and counter_id != 'all':
                cur.execute('''
                    SELECT COUNT(*)
                    FROM counter_events
                    WHERE counter_id = ? AND timestamp >= ? AND timestamp <= ? AND event_type = 'unattended_alert'
                ''', (counter_id, start_ts, end_ts))
            else:
                cur.execute('''
                    SELECT COUNT(*)
                    FROM counter_events
                    WHERE timestamp >= ? AND timestamp <= ? AND event_type = 'unattended_alert'
                ''', (start_ts, end_ts))
            unatt_cnt = cur.fetchone()[0] or 0

            # Total events
            if counter_id and counter_id != 'all':
                cur.execute('''
                    SELECT COUNT(*)
                    FROM counter_events
                    WHERE counter_id = ? AND timestamp >= ? AND timestamp <= ?
                ''', (counter_id, start_ts, end_ts))
            else:
                cur.execute('''
                    SELECT COUNT(*)
                    FROM counter_events
                    WHERE timestamp >= ? AND timestamp <= ?
                ''', (start_ts, end_ts))
            tot_events = cur.fetchone()[0] or 0

            return {
                'max_queue': max_q,
                'max_queue_time': peak_time,
                'hist_avg_wait': hist_wait,
                'hist_avg_queue': hist_q,
                'unattended_events': unatt_cnt,
                'total_events': tot_events
            }

    def get_events(self, limit=100, counter_id=None, severity=None, time_range='today', category=None):
        with self.lock:
            cur = self.db.cursor()
            start_ts, end_ts = _get_time_window(time_range)
            query = 'SELECT id, timestamp, counter_id, counter_name, event_type, severity, queue_length, avg_wait_seconds, staff_present, unattended_seconds, details, (photo IS NOT NULL), (crop_photo IS NOT NULL) FROM counter_events WHERE timestamp >= ? AND timestamp <= ?'
            params = [start_ts, end_ts]
            if counter_id and counter_id != 'all':
                query += ' AND counter_id = ?'
                params.append(counter_id)
            if severity and severity != 'all':
                query += ' AND severity = ?'
                params.append(severity)
            if category and category != 'all':
                if category == 'queue':
                    query += " AND event_type IN ('high_queue', 'unattended_alert')"
                elif category == 'mobile':
                    query += " AND event_type LIKE '%phone%'"
                elif category == 'anger':
                    query += " AND event_type IN ('anger_detected', 'customer_agitation', 'customer_anger')"
            query += ' ORDER BY timestamp DESC LIMIT ?'
            params.append(limit)

            cur.execute(query, params)
            rows = cur.fetchall()
            events = []
            for r in rows:
                events.append({
                    'id': r[0],
                    'timestamp': r[1],
                    'time': format_ist_short(r[1]),
                    'full_time': format_ist_time(r[1]),
                    'date': format_ist_time(r[1], '%d %b %Y'),
                    'counter_id': r[2],
                    'counter_name': r[3],
                    'event_type': r[4],
                    'severity': r[5],
                    'queue_length': r[6],
                    'avg_wait_seconds': r[7],
                    'staff_present': bool(r[8]),
                    'unattended_seconds': r[9],
                    'details': str(r[10] or '').replace('patient(s)', 'customer(s)').replace('patients', 'customers').replace('patient', 'customer'),
                    'photo_url': f'/api/events/{r[0]}/photo' if (len(r) > 11 and r[11]) else None,
                    'crop_url': f'/api/events/{r[0]}/crop' if (len(r) > 12 and r[12]) else None,
                })
            return events

    def get_event_category_counts(self, counter_id=None, time_range='today'):
        with self.lock:
            cur = self.db.cursor()
            start_ts, end_ts = _get_time_window(time_range)
            query = 'SELECT event_type, count(*) FROM counter_events WHERE timestamp >= ? AND timestamp <= ?'
            params = [start_ts, end_ts]
            if counter_id and counter_id != 'all':
                query += ' AND counter_id = ?'
                params.append(counter_id)
            query += ' GROUP BY event_type'
            cur.execute(query, params)
            rows = cur.fetchall()
            counts = {'all': 0, 'queue': 0, 'mobile': 0, 'anger': 0}
            for etype, cnt in rows:
                counts['all'] += cnt
                if etype in ('high_queue', 'unattended_alert'):
                    counts['queue'] += cnt
                elif 'phone' in etype:
                    counts['mobile'] += cnt
                elif etype in ('anger_detected', 'customer_agitation', 'customer_anger'):
                    counts['anger'] += cnt
            return counts


# ── Centroid & IoU Multi-Person Tracker ─────────────────────────────────────
class Track:
    def __init__(self, track_id, bbox, conf, now):
        self.track_id = track_id
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.conf = conf
        self.first_seen = now
        self.last_seen = now
        self.entry_queue_time = None
        self.dwell_seconds = 0.0
        self.role = 'unknown'
        self.misses = 0
        self.is_employee = False
        self.employee_id = None
        self.employee_name = None
        self.employee_candidate = None
        self.employee_hits = 0
        self.staff_since = None
        self.last_face_check = 0.0
        self.last_guest_check = 0.0
        self.last_touch = 0.0
        self.customer_id = None
        self.customer_code = None
        self.guest_candidate = None
        self.guest_hits = 0
        self.guest_emb = None
        self.guest_photo = ''
        self.skip_guest = False
        self.in_staff_zone = False
        self.in_queue_zone = False

    @property
    def bottom_mid(self):
        return ((self.bbox[0] + self.bbox[2]) / 2.0, float(self.bbox[3]))

    @property
    def centroid(self):
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    def update(self, bbox, conf, now):
        self.bbox = bbox
        self.conf = conf
        self.last_seen = now
        self.misses = 0

    def is_dead(self, now, max_age_seconds=3.5):
        return (now - self.last_seen) > max_age_seconds


def _iou(box_a, box_b):
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _boxes_overlap(box_a, box_b, min_iou=0.15, min_coverage=0.30):
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return False
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    cov = inter / min(area_a, area_b) if min(area_a, area_b) > 0 else 0.0
    return iou >= min_iou or cov >= min_coverage


def _mobile_matches_person(person_box, mobile_dets, pad=18):
    """Return True if any detected 'mobile' box overlaps or centers within padded person_box."""
    px1, py1, px2, py2 = person_box[0] - pad, person_box[1] - pad, person_box[2] + pad, person_box[3] + pad
    padded = (px1, py1, px2, py2)
    for mb, _ in mobile_dets:
        mcx = (mb[0] + mb[2]) * 0.5
        mcy = (mb[1] + mb[3]) * 0.5
        if (px1 <= mcx <= px2 and py1 <= mcy <= py2) or _boxes_overlap(mb, padded, min_iou=0.01, min_coverage=0.40):
            return True
    return False


def _point_in_norm_poly(point_norm, poly_norm):
    pts = np.array([[p[0] * 1000, p[1] * 1000] for p in poly_norm], dtype=np.int32)
    test_pt = (point_norm[0] * 1000, point_norm[1] * 1000)
    return cv2.pointPolygonTest(pts, test_pt, False) >= 0


def estimate_zone_capacity(poly_norm):
    """
    Calculates recommended maximum queue capacity based on the polygon area.
    Bakery queue spacing: about 0.8m to 1.0m per person in the queue.
    """
    n = len(poly_norm)
    if n < 3:
        return 5
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += poly_norm[i][0] * poly_norm[j][1] - poly_norm[j][0] * poly_norm[i][1]
    area = abs(area) / 2.0
    rec = int(round(area / 0.0125))
    return max(2, min(25, rec))


# ── Counter Worker ───────────────────────────────────────────────────────────
# ── RTSP Grabber (Non-Blocking Low-Latency Capture) ─────────────────────────
class RTSPGrabber(threading.Thread):
    """Dedicated background RTSP frame grabber to prevent buffer bloat and packet drops."""
    def __init__(self, stream_url):
        super().__init__(daemon=True, name=f"Grabber-{stream_url.split('/')[-1]}")
        self.stream_url = stream_url
        self.running = True
        self.lock = threading.Lock()
        self.latest_frame = None
        self.is_connected = False
        self.last_frame_time = 0.0
        self.preview_jpeg = None
        self.preview_time = 0.0
        self._last_encode = 0.0

    def run(self):
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|loglevel;error'
        while self.running:
            cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            if not cap.isOpened():
                cap.release()
                with self.lock:
                    self.is_connected = False
                    self.latest_frame = None
                time.sleep(3.0)
                continue

            with self.lock:
                self.is_connected = True

            while self.running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    with self.lock:
                        self.is_connected = False
                    break

                # Discard corrupted / solid grey concealment frames from bad packet decode (subsampled for speed)
                if frame[::8, ::8].std() < 12.0:
                    continue

                now = time.time()
                with self.lock:
                    self.latest_frame = frame
                    self.is_connected = True
                    self.last_frame_time = now
                if now - self._last_encode >= 0.12:
                    self._last_encode = now
                    view_h, view_w = frame.shape[:2]
                    view = frame
                    if view_w > 1280:
                        view = cv2.resize(frame, (1280, max(1, int(view_h * 1280 / view_w))), interpolation=cv2.INTER_AREA)
                    ok_j, buf = cv2.imencode('.jpg', view, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok_j:
                        with self.lock:
                            self.preview_jpeg = buf.tobytes()
                            self.preview_time = now

            cap.release()
            time.sleep(1.0)

    def get_latest_frame(self):
        with self.lock:
            if self.latest_frame is None or (time.time() - self.last_frame_time > 10.0):
                return None, False
            return self.latest_frame.copy(), self.is_connected

    def stop(self):
        self.running = False


def generate_standby_frame(counter_id, counter_name, stream_url, target_w=1280, target_h=720):
    img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    img[:] = (20, 22, 26)  # Dark slate background

    # Subtle gridlines
    for y in range(0, target_h, 40):
        cv2.line(img, (0, y), (target_w, y), (30, 34, 40), 1)
    for x in range(0, target_w, 40):
        cv2.line(img, (x, 0), (x, target_h), (30, 34, 40), 1)

    # Top header bar
    cv2.rectangle(img, (0, 0), (target_w, 38), (12, 14, 18), -1)
    ist_time = time.strftime('%Y-%m-%d %H:%M:%S IST', time.gmtime(time.time() + 19800))
    cv2.putText(img, f"HARLEY'S — {counter_name.upper()} | {ist_time}", (16, 25),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (220, 225, 230), 1, cv2.LINE_AA)
    cv2.putText(img, "[STANDBY RELAY]", (target_w - 180, 25),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (250, 180, 50), 1, cv2.LINE_AA)

    # Center Alert Card
    box_w, box_h = 640, 240
    bx1 = (target_w - box_w) // 2
    by1 = (target_h - box_h) // 2
    bx2 = bx1 + box_w
    by2 = by1 + box_h
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (28, 32, 38), -1)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (70, 75, 85), 1)

    # Status Pill
    cv2.rectangle(img, (bx1 + 25, by1 + 25), (bx1 + 340, by1 + 60), (30, 100, 230), -1)
    cv2.putText(img, "RTSP CAMERA SIGNAL OFFLINE", (bx1 + 35, by1 + 49),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(img, f"CHANNEL: {counter_name}", (bx1 + 25, by1 + 95),
                cv2.FONT_HERSHEY_DUPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"SOURCE: {stream_url}", (bx1 + 25, by1 + 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 170, 180), 1, cv2.LINE_AA)
    cv2.putText(img, "STATUS: Auto-reconnecting to stream relay every 3 seconds", (bx1 + 25, by1 + 165),
                cv2.FONT_HERSHEY_DUPLEX, 0.50, (80, 220, 100), 1, cv2.LINE_AA)
    cv2.putText(img, "Live video will resume automatically when camera pushes frames.", (bx1 + 25, by1 + 195),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 145, 155), 1, cv2.LINE_AA)

    return img

class CounterWorker(threading.Thread):
    def __init__(self, config, store, model_pool):
        super().__init__(daemon=True, name=f"Worker-{config['id']}")
        self.config = config
        self.store = store
        self.model_pool = model_pool
        self.lock = threading.RLock()
        self.running = True

        self.staff_zone = config['staff_zone']
        self.queue_zone = config['queue_zone']
        self.capacity_threshold = int(config.get('capacity_threshold', 5))
        self.unattended_seconds = int(config.get('unattended_seconds', 60))
        self.service_time_mins = float(config.get('service_time_mins', 2.5))
        self.monitoring_start = str(config.get('monitoring_start', '09:00'))
        self.monitoring_end = str(config.get('monitoring_end', '17:00'))
        self.is_24_7 = bool(config.get('is_24_7', False))
        self.phone_staff_only = bool(config.get('phone_staff_only', PHONE_DETECTION_STAFF_ZONE_ONLY))

        self.latest_jpeg = None
        self.latest_frame_time = 0.0
        self.grabber = None
        self.latest_snapshot = None
        self.fps = 0.0
        self.scan_ms = 0.0
        self.error = 'Connecting to camera...'

        self.tracks = []
        self.next_track_id = 1
        self.staff_present = False
        self.staff_count = 0
        self.queue_length = 0
        self.avg_wait_seconds = 0.0
        self.max_wait_seconds = 0.0
        self.status = 'idle'

        self.unattended_start_time = None
        self.current_unattended_seconds = 0
        self.last_unattended_alert_sent = 0
        self.last_queue_alert_sent = 0
        self.last_phone_alert_sent = 0
        self.frame_idx = 0
        self.active_phone_detections = []
        self.phone_usage_active = False
        self.active_anger_detections = []
        self.last_anger_alert_sent = 0
        self.anger_active = False
        self.anger_detected_active = False
        self.max_anger_conf = 0.0

    def is_in_monitoring_hours(self):
        if self.is_24_7:
            return True, "24/7 (Always Active)"

        # Current time in IST (+5:30)
        ist_offset_s = 5.5 * 3600
        now_ist = time.gmtime(time.time() + ist_offset_s)
        cur_min = now_ist.tm_hour * 60 + now_ist.tm_min

        try:
            sh, sm = map(int, (self.monitoring_start or "09:00").split(':'))
            eh, em = map(int, (self.monitoring_end or "17:00").split(':'))
        except Exception:
            sh, sm = 9, 0
            eh, em = 17, 0

        start_min = sh * 60 + sm
        end_min = eh * 60 + em

        sh_ampm = f"{sh % 12 or 12:02d}:{sm:02d} {'AM' if sh < 12 else 'PM'}"
        eh_ampm = f"{eh % 12 or 12:02d}:{em:02d} {'AM' if eh < 12 else 'PM'}"
        schedule_label = f"{sh_ampm} - {eh_ampm} IST"

        if start_min <= end_min:
            in_hours = (start_min <= cur_min <= end_min)
        else:
            # Overnight shift, e.g. 20:00 to 08:00
            in_hours = (cur_min >= start_min or cur_min <= end_min)

        return in_hours, schedule_label

    def update_zones(self, new_config):
        with self.lock:
            if new_config.get('name'):
                self.config['name'] = str(new_config['name']).strip()
            if 'staff_zone' in new_config:
                self.staff_zone = new_config['staff_zone']
            if 'queue_zone' in new_config:
                self.queue_zone = new_config['queue_zone']
            if 'capacity_threshold' in new_config:
                self.capacity_threshold = int(new_config['capacity_threshold'])
            if 'unattended_seconds' in new_config:
                self.unattended_seconds = int(new_config['unattended_seconds'])
            if 'service_time_mins' in new_config:
                self.service_time_mins = float(new_config['service_time_mins'])
            if 'monitoring_start' in new_config:
                self.monitoring_start = str(new_config['monitoring_start'])
                self.config['monitoring_start'] = self.monitoring_start
            if 'monitoring_end' in new_config:
                self.monitoring_end = str(new_config['monitoring_end'])
                self.config['monitoring_end'] = self.monitoring_end
            if 'is_24_7' in new_config:
                self.is_24_7 = bool(new_config['is_24_7'])
                self.config['is_24_7'] = self.is_24_7
            if 'phone_staff_only' in new_config:
                self.phone_staff_only = bool(new_config['phone_staff_only'])
                self.config['phone_staff_only'] = self.phone_staff_only

    def stop(self):
        self.running = False
        if self.grabber is not None:
            self.grabber.stop()

    def run(self):
        stream_url = self.config['stream']
        if CURRENT_FEED_MODE == 'demo':
            counter_id = self.config.get('id', '')
            stream_url = DEMO_COUNTER_RECORDINGS.get(counter_id, str(RECORDINGS_DIR / "reception1"))
        elif USE_VIDEO_FALLBACK:
            counter_video = VIDEOS_DIR / f"{self.config['id']}.mp4"
            if not counter_video.exists():
                counter_video = VIDEOS_DIR / VIDEO_FALLBACK_FILE
            if counter_video.exists():
                stream_url = str(counter_video)
        elif not stream_url.startswith('rtsp://') and not stream_url.startswith('http://'):
            stream_url = f"{RTSP_BASE}/{stream_url}"

        playlist = get_playlist(stream_url)
        playlist_idx = 0
        current_source = playlist[playlist_idx] if playlist else stream_url
        is_file = (playlist and len(playlist) > 0 and os.path.isfile(playlist[0])) or os.path.isfile(current_source)

        if not is_file:
            # Live RTSP: launch dedicated non-blocking grabber
            self.grabber = RTSPGrabber(stream_url)
            self.grabber.start()

        cap = None
        video_fps = 25.0
        frame_times = collections.deque(maxlen=30)

        while self.running:
            t0 = time.time()
            frame = None

            if is_file:
                if cap is None or not cap.isOpened():
                    current_source = playlist[playlist_idx] if (playlist and playlist_idx < len(playlist)) else stream_url
                    cap = cv2.VideoCapture(current_source, cv2.CAP_FFMPEG)
                    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

                ret, frame = cap.read() if cap else (False, None)
                if not ret or frame is None:
                    if playlist and len(playlist) > 0:
                        playlist_idx = (playlist_idx + 1) % len(playlist)
                        current_source = playlist[playlist_idx]
                        if cap:
                            cap.release()
                        cap = cv2.VideoCapture(current_source, cv2.CAP_FFMPEG)
                        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                        # Skip initial flat grey keyframe priming frames
                        for _ in range(4):
                            ret, frame = cap.read()
                            if ret and frame is not None and frame.std() >= 15.0:
                                break
                        if not ret or frame is None:
                            time.sleep(0.05)
                            continue
                    else:
                        time.sleep(0.1)
                        continue
            else:
                # Live RTSP non-blocking grabber
                frame, connected = self.grabber.get_latest_frame()
                if not connected or frame is None:
                    with self.lock:
                        self.error = f"Stream offline ({self.config['stream']}), standby mode"
                        standby = generate_standby_frame(self.config['id'], self.config['name'], stream_url)
                        _, fb_enc = cv2.imencode('.jpg', standby, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        self.latest_jpeg = fb_enc.tobytes()
                        self.latest_frame_time = time.time()
                        self.fps = 0.0
                    time.sleep(0.2)
                    continue

            with self.lock:
                self.error = None

            h, w = frame.shape[:2]
            now = time.time()

            with self.lock:
                if self.latest_snapshot is None or (now % 3.0 < 0.15):
                    _, snap_buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    self.latest_snapshot = snap_buf.tobytes()
                staff_poly = self.staff_zone
                queue_poly = self.queue_zone
                cap_thresh = self.capacity_threshold
                unattend_sec = self.unattended_seconds
                serv_mins = self.service_time_mins
                phone_staff_only = getattr(self, 'phone_staff_only', PHONE_DETECTION_STAFF_ZONE_ONLY)

            self.frame_idx += 1
            run_person_scan = (self.frame_idx % PERSON_SCAN_INTERVAL == 0) or (len(self.tracks) == 0)
            run_phone_scan = (self.model_pool.phone_model is not None) and (self.frame_idx % PHONE_SCAN_INTERVAL == 0)

            results = None
            if run_person_scan or run_phone_scan:
                with self.model_pool.lock:
                    if run_person_scan:
                        results = self.model_pool.model.predict(
                            frame,
                            classes=[0],
                            conf=0.35,
                            verbose=False,
                            device=DEVICE,
                            imgsz=640
                        )

                    # Mobile Phone Detection (strict cadence; adaptive imgsz for smooth CPU streaming)
                    if run_phone_scan:
                        query_conf = min(PHONE_CONFIDENCE_THRESHOLD, MOBILE_OBJECT_CONFIDENCE_THRESHOLD) if self.model_pool.phone_mobile_classes else PHONE_CONFIDENCE_THRESHOLD
                        phone_res = self.model_pool.phone_model.predict(
                            frame,
                            classes=self.model_pool.phone_query_classes,  # using_phone + not_using_phone + mobile
                            conf=query_conf,
                            verbose=False,
                            device=DEVICE,
                            imgsz=PHONE_DETECTION_IMGSZ
                        )
                        using_set = set(self.model_pool.phone_using_classes)
                        not_using_set = set(self.model_pool.phone_not_using_classes)
                        mobile_set = set(self.model_pool.phone_mobile_classes)

                        using_dets = []
                        not_using_dets = []
                        mobile_dets = []
                        for pr in phone_res:
                            if pr.boxes is not None and len(pr.boxes) > 0:
                                p_boxes = np.nan_to_num(pr.boxes.xyxy.cpu().numpy(), nan=0.0).astype(int)
                                p_confs = pr.boxes.conf.cpu().numpy()
                                p_clss = pr.boxes.cls.cpu().numpy().astype(int)
                                for pb, pc, cls_id in zip(p_boxes, p_confs, p_clss):
                                    pc_f = float(pc)
                                    if cls_id in using_set and pc_f >= PHONE_CONFIDENCE_THRESHOLD:
                                        using_dets.append((pb, pc_f))
                                    elif cls_id in not_using_set:
                                        not_using_dets.append((pb, pc_f))
                                    elif cls_id in mobile_set and pc_f >= MOBILE_OBJECT_CONFIDENCE_THRESHOLD:
                                        mobile_dets.append((pb, pc_f))

                        fresh_phone_dets = []
                        has_mobile_class = bool(mobile_set)
                        for pb, pc in using_dets:
                            # Multi-point zone check relative to staff zone
                            p_cx = (pb[0] + pb[2]) / 2.0
                            p_cy = (pb[1] + pb[3]) / 2.0
                            p_foot_y = float(pb[3]) - 2.0
                            p_torso_y = pb[1] + 0.35 * (pb[3] - pb[1])
                            norm_pt_center = (p_cx / w, p_cy / h)
                            norm_pt_foot = (p_cx / w, p_foot_y / h)
                            norm_pt_torso = (p_cx / w, p_torso_y / h)

                            in_staff_zone = (
                                _point_in_norm_poly(norm_pt_center, staff_poly) or
                                _point_in_norm_poly(norm_pt_foot, staff_poly) or
                                _point_in_norm_poly(norm_pt_torso, staff_poly)
                            )

                            # If configured to restrict detection to staff zone, skip detections outside
                            if phone_staff_only and not in_staff_zone:
                                continue

                            # Suppress if an overlapping not_using_phone prediction beats/equals using_phone
                            overlapping_not_using = [
                                nc for nb, nc in not_using_dets
                                if _boxes_overlap(pb, nb, min_iou=0.35, min_coverage=0.55)
                            ]
                            if overlapping_not_using and max(overlapping_not_using) >= pc:
                                continue

                            # Require an actual 'mobile' detection on/near this person when model supports it
                            if has_mobile_class and (not mobile_dets or not _mobile_matches_person(pb, mobile_dets)):
                                continue

                            # Overlap with tracked person
                            overlaps_person = len(self.tracks) == 0 or any(
                                _boxes_overlap(pb, tr.bbox)
                                for tr in self.tracks if tr.misses == 0
                            )
                            if overlaps_person:
                                fresh_phone_dets.append((pb, pc, now))
                        self.active_phone_detections = fresh_phone_dets

            if not run_phone_scan:
                # Retain active phone boxes briefly between cadenced scans without stalling CPU
                self.active_phone_detections = [pd for pd in self.active_phone_detections if (now - pd[2]) < 3.5]

            scan_elapsed = (time.time() - t0) * 1000

            if results is not None:
                detections = []
                for r in results:
                    if r.boxes is not None and len(r.boxes) > 0:
                        xyxy = np.nan_to_num(r.boxes.xyxy.cpu().numpy(), nan=0.0).astype(int)
                        confs = r.boxes.conf.cpu().numpy()
                        for box, conf in zip(xyxy, confs):
                            detections.append((box, float(conf)))

                matched_tracks = set()
                matched_dets = set()

                for ti, tr in enumerate(self.tracks):
                    best_iou = 0.0
                    best_di = -1
                    for di, (box, conf) in enumerate(detections):
                        if di in matched_dets:
                            continue
                        iou = _iou(tr.bbox, box)
                        if iou > 0.25 and iou > best_iou:
                            best_iou = iou
                            best_di = di
                    if best_di >= 0:
                        tr.update(detections[best_di][0], detections[best_di][1], now)
                        matched_tracks.add(ti)
                        matched_dets.add(best_di)
                    else:
                        tr.misses += 1

                for di, (box, conf) in enumerate(detections):
                    if di not in matched_dets:
                        # Skip duplicate overlapping boxes for an already-tracked active person
                        is_dup = any(
                            tr.misses == 0 and _boxes_overlap(tr.bbox, box, min_iou=0.35, min_coverage=0.65)
                            for tr in self.tracks
                        )
                        if is_dup:
                            continue
                        new_tr = Track(self.next_track_id, box, conf, now)
                        self.next_track_id += 1
                        self.tracks.append(new_tr)

                self.tracks = [t for t in self.tracks if not t.is_dead(now, max_age_seconds=3.5)]

            persons_in_staff = 0
            persons_in_queue = []
            queue_candidates = []
            for tr in self.tracks:
                foot_x = (tr.bbox[0] + tr.bbox[2]) / 2.0
                foot_y = float(tr.bbox[3]) - 2.0
                pt_foot = (foot_x / w, foot_y / h)
                center_y = (tr.bbox[1] + tr.bbox[3]) / 2.0
                torso_y = tr.bbox[1] + 0.35 * (tr.bbox[3] - tr.bbox[1])
                pt_center = (foot_x / w, center_y / h)
                pt_torso = (foot_x / w, torso_y / h)

                in_staff = (
                    _point_in_norm_poly(pt_foot, staff_poly) or
                    _point_in_norm_poly(pt_center, staff_poly) or
                    _point_in_norm_poly(pt_torso, staff_poly)
                )
                in_queue = _point_in_norm_poly(pt_foot, queue_poly)
                # Staff always takes priority over queue so staff members are never counted as customers.
                if in_staff or tr.is_employee:
                    in_queue = False
                tr.in_staff_zone = in_staff
                tr.in_queue_zone = in_queue
                if in_staff:
                    if tr.staff_since is None:
                        tr.staff_since = now
                else:
                    tr.staff_since = None
                if in_queue and not tr.is_employee and tr.misses == 0:
                    queue_candidates.append(tr)

            if queue_candidates and (self.frame_idx % EMPLOYEE_SCAN_INTERVAL == 0):
                self.model_pool.refresh_staff_gallery()
                checked = 0
                for tr in queue_candidates:
                    if checked >= 2 or (now - tr.last_face_check) < 1.5:
                        continue
                    tr.last_face_check = now
                    checked += 1
                    emp_id, emp_name, score = self.model_pool.match_employee(frame, tr.bbox)
                    if emp_id and score >= max(0.55, EMPLOYEE_FACE_SIM):
                        if tr.employee_candidate == emp_id:
                            tr.employee_hits += 1
                        else:
                            tr.employee_candidate = emp_id
                            tr.employee_hits = 1
                            tr.employee_name = emp_name
                        if tr.employee_hits >= 2:
                            tr.is_employee = True
                            tr.employee_id = emp_id
                            tr.employee_name = emp_name
                    elif 0 < score < 0.42:
                        tr.employee_candidate = None
                        tr.employee_hits = 0

            self._note_customers(frame, now)

            for tr in self.tracks:
                if tr.in_staff_zone or tr.is_employee:
                    tr.role = 'staff'
                    if tr.misses == 0:
                        persons_in_staff += 1
                    tr.entry_queue_time = None
                    tr.dwell_seconds = 0.0
                elif tr.in_queue_zone:
                    if tr.entry_queue_time is None:
                        tr.entry_queue_time = now
                    tr.dwell_seconds = max(0.0, now - tr.entry_queue_time)

                    if tr.dwell_seconds >= 1.2:
                        tr.role = 'queue'
                        # Only count currently visible tracks (misses == 0) so stale/ghost tracks never inflate queue_count
                        if tr.misses == 0:
                            persons_in_queue.append(tr)
                    else:
                        tr.role = 'entering_queue'
                else:
                    tr.role = 'other'
                    tr.entry_queue_time = None
                    tr.dwell_seconds = 0.0

            on_duty = sum(1 for tr in self.tracks if tr.misses == 0 and tr.role == 'staff')
            staff_present = on_duty > 0
            queue_count = len(persons_in_queue)
            dwell_times = [t.dwell_seconds for t in persons_in_queue]
            avg_dwell = np.mean(dwell_times) if dwell_times else 0.0
            max_dwell = max(dwell_times) if dwell_times else 0.0

            in_monitoring, sched_label = self.is_in_monitoring_hours()
            status = 'normal'
            unattend_duration = 0

            if not in_monitoring:
                status = 'closed'
                self.unattended_start_time = None
                unattend_duration = 0
            elif queue_count > 0:
                if staff_present:
                    self.unattended_start_time = None
                    if queue_count > cap_thresh:
                        status = 'high_queue'
                    else:
                        status = 'normal'
                else:
                    if self.unattended_start_time is None:
                        self.unattended_start_time = now
                    unattend_duration = int(now - self.unattended_start_time)

                    if unattend_duration >= unattend_sec:
                        status = 'unattended'
                    else:
                        status = 'staff_away'
            else:
                self.unattended_start_time = None
                status = 'idle' if staff_present else 'idle_unstaffed'

            # ── Mobile Phone Detection: Staff Desk Monitoring Only ──
            staff_using_phone = False
            max_phone_conf = 0.0

            for pb, pc, _ in getattr(self, 'active_phone_detections', []):
                p_cx = (pb[0] + pb[2]) / 2.0
                p_cy = (pb[1] + pb[3]) / 2.0
                p_foot_y = float(pb[3]) - 2.0
                p_torso_y = pb[1] + 0.35 * (pb[3] - pb[1])
                norm_pt_center = (p_cx / w, p_cy / h)
                norm_pt_foot = (p_cx / w, p_foot_y / h)
                norm_pt_torso = (p_cx / w, p_torso_y / h)

                in_staff = (
                    _point_in_norm_poly(norm_pt_center, staff_poly) or
                    _point_in_norm_poly(norm_pt_foot, staff_poly) or
                    _point_in_norm_poly(norm_pt_torso, staff_poly)
                )

                matched_track_role = None
                for tr in self.tracks:
                    if tr.misses == 0 and _boxes_overlap(tr.bbox, pb):
                        matched_track_role = tr.role
                        break

                if in_staff or matched_track_role == 'staff':
                    staff_using_phone = True
                    max_phone_conf = max(max_phone_conf, pc)

            self.phone_usage_active = staff_using_phone

            # ── Customer Agitation & Anger Emotion Detection (Cadenced) ──
            fresh_anger_dets = []
            if ENABLE_ANGER_DETECTION and getattr(self.model_pool, 'face_detector', None) is not None and getattr(self.model_pool, 'fer_model', None) is not None:
                if self.frame_idx % ANGER_SCAN_INTERVAL == 0:
                    if ANGER_DETECTION_CUSTOMER_ZONE_ONLY:
                        target_tracks = [t for t in self.tracks if t.misses == 0 and t.role in ('queue', 'entering_queue')]
                    else:
                        target_tracks = [t for t in self.tracks if t.misses == 0]
                    for tr in target_tracks:
                        tx1, ty1, tx2, ty2 = tr.bbox
                        px1 = max(0, tx1)
                        py1 = max(0, ty1)
                        px2 = min(w, tx2)
                        py2 = min(h, ty2)
                        pw = px2 - px1
                        ph = py2 - py1
                        if pw < 30 or ph < 30:
                            continue

                        person_crop = np.ascontiguousarray(frame[py1:py2, px1:px2])
                        try:
                            face_lock = getattr(self.model_pool, 'face_lock', self.model_pool.lock)
                            with face_lock:
                                self.model_pool.face_detector.setInputSize((int(pw), int(ph)))
                                _, faces = self.model_pool.face_detector.detect(person_crop)
                            if faces is not None and len(faces) > 0:
                                for face in faces:
                                    f_conf = float(face[-1])
                                    if not np.isfinite(f_conf) or f_conf < 0.50:
                                        continue
                                    if not np.isfinite(face[0:4]).all():
                                        continue
                                    fx, fy, fw, fh = face[0:4].astype(int)
                                    if fw <= 0 or fh <= 0:
                                        continue
                                    gx1 = max(0, min(w, px1 + fx))
                                    gy1 = max(0, min(h, py1 + fy))
                                    gx2 = max(0, min(w, px1 + fx + fw))
                                    gy2 = max(0, min(h, py1 + fy + fh))
                                    if (gx2 - gx1) < 20 or (gy2 - gy1) < 20:
                                        continue

                                    face_crop = frame[gy1:gy2, gx1:gx2]
                                    f_resized = cv2.resize(face_crop, (112, 112))
                                    f_rgb = cv2.cvtColor(f_resized, cv2.COLOR_BGR2RGB)
                                    f_tensor = torch.from_numpy(f_rgb).permute(2, 0, 1).float() / 255.0
                                    f_tensor = ((f_tensor - 0.5) / 0.5).unsqueeze(0)
                                    with face_lock:
                                        with torch.no_grad():
                                            f_logits = self.model_pool.fer_model(f_tensor)
                                            if isinstance(f_logits, tuple):
                                                f_logits = f_logits[0]
                                            f_probs = torch.softmax(f_logits, dim=1).squeeze(0).cpu().numpy()
                                    anger_score = float(f_probs[6])
                                    dom_idx = int(np.argmax(f_probs))
                                    dom_label = EMOTION_LABELS[dom_idx]
                                    dom_conf = float(f_probs[dom_idx])

                                    if anger_score >= ANGER_THRESHOLD or (dom_label == 'anger' and dom_conf >= ANGER_THRESHOLD):
                                        fresh_anger_dets.append(([gx1, gy1, gx2, gy2], anger_score, now, tr.track_id))
                        except Exception:
                            pass
                    self.active_anger_detections = fresh_anger_dets
                else:
                    self.active_anger_detections = [ad for ad in self.active_anger_detections if (now - ad[2]) < 1.5]
            else:
                self.active_anger_detections = []

            self.anger_active = len(self.active_anger_detections) > 0
            self.anger_detected_active = self.anger_active
            self.max_anger_conf = max((ad[1] for ad in self.active_anger_detections), default=0.0)

            # ── 720p Resolution Downscaling Optimization (Saves 93% Bandwidth) ──
            target_w, target_h = 1280, 720
            if w > 1280:
                hud_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                scale_x = target_w / float(w)
                scale_y = target_h / float(h)
            else:
                hud_frame = frame.copy()
                scale_x = 1.0
                scale_y = 1.0

            self._render_hud(hud_frame, staff_poly, queue_poly, self.tracks, staff_present,
                             persons_in_staff, queue_count, avg_dwell, status, unattend_duration,
                             cap_thresh, serv_mins, in_monitoring, is_file, scale_x=scale_x, scale_y=scale_y)

            _, enc = cv2.imencode('.jpg', hud_frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            jpeg_bytes = enc.tobytes()

            # Trigger incident alert events with annotated snapshot evidence
            if in_monitoring and queue_count > 0:
                if staff_present and queue_count > cap_thresh:
                    if getattr(self, 'high_queue_since', None) is None:
                        self.high_queue_since = now
                    if (now - self.high_queue_since) >= 2.0 and (now - self.last_queue_alert_sent) > 60:
                        self.last_queue_alert_sent = now
                        self.store.log_event({
                            'counter_id': self.config['id'],
                            'counter_name': self.config['name'],
                            'event_type': 'high_queue',
                            'severity': 'medium',
                            'queue_length': queue_count,
                            'avg_wait_seconds': avg_dwell,
                            'staff_present': True,
                            'unattended_seconds': 0,
                            'details': f"Queue length ({queue_count}) exceeded capacity threshold ({cap_thresh})",
                            'photo': jpeg_bytes
                        })
                else:
                    self.high_queue_since = None
                if not staff_present and unattend_duration >= unattend_sec:
                    if now - self.last_unattended_alert_sent > 90:
                        self.last_unattended_alert_sent = now
                        self.store.log_event({
                            'counter_id': self.config['id'],
                            'counter_name': self.config['name'],
                            'event_type': 'unattended_alert',
                            'severity': 'high',
                            'queue_length': queue_count,
                            'avg_wait_seconds': avg_dwell,
                            'staff_present': False,
                            'unattended_seconds': unattend_duration,
                            'details': f"Counter unattended for {unattend_duration}s with {queue_count} customer(s) waiting",
                            'photo': jpeg_bytes
                        })

            if staff_using_phone and (now - self.last_phone_alert_sent > 30):
                self.last_phone_alert_sent = now
                crop_photo = None
                for pb, pc, _ in getattr(self, 'active_phone_detections', []):
                    pad = 20
                    px1 = max(0, int(pb[0] - pad))
                    py1 = max(0, int(pb[1] - pad))
                    px2 = min(w, int(pb[2] + pad))
                    py2 = min(h, int(pb[3] + pad))
                    if px2 > px1 and py2 > py1:
                        ok_c, enc_c = cv2.imencode('.jpg', frame[py1:py2, px1:px2], [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok_c:
                            crop_photo = enc_c.tobytes()
                        break

                self.store.log_event({
                    'counter_id': self.config['id'],
                    'counter_name': self.config['name'],
                    'event_type': 'phone_usage_staff',
                    'severity': 'medium',
                    'queue_length': queue_count,
                    'avg_wait_seconds': avg_dwell,
                    'staff_present': staff_present,
                    'unattended_seconds': unattend_duration,
                    'details': f"Staff member on active duty observed using mobile phone (Confidence: {max_phone_conf*100:.0f}%)",
                    'photo': jpeg_bytes,
                    'crop_photo': crop_photo
                })

            if self.anger_active and (now - self.last_anger_alert_sent > 30):
                self.last_anger_alert_sent = now
                crop_photo = None
                max_anger_conf = max([ad[1] for ad in self.active_anger_detections]) if self.active_anger_detections else ANGER_THRESHOLD
                for ab, ac, _, _ in getattr(self, 'active_anger_detections', []):
                    pad = 30
                    ax1 = max(0, int(ab[0] - pad))
                    ay1 = max(0, int(ab[1] - pad))
                    ax2 = min(w, int(ab[2] + pad))
                    ay2 = min(h, int(ab[3] + pad))
                    if ax2 > ax1 and ay2 > ay1:
                        ok_c, enc_c = cv2.imencode('.jpg', frame[ay1:ay2, ax1:ax2], [cv2.IMWRITE_JPEG_QUALITY, 90])
                        if ok_c:
                            crop_photo = enc_c.tobytes()
                        break

                self.store.log_event({
                    'counter_id': self.config['id'],
                    'counter_name': self.config['name'],
                    'event_type': 'anger_detected',
                    'severity': 'high',
                    'queue_length': queue_count,
                    'avg_wait_seconds': avg_dwell,
                    'staff_present': staff_present,
                    'unattended_seconds': unattend_duration,
                    'details': f"Customer agitation / angry facial expression detected at counter (Confidence: {max_anger_conf*100:.0f}%)",
                    'photo': jpeg_bytes,
                    'crop_photo': crop_photo
                })

            frame_times.append(time.time() - t0)
            fps = round(1.0 / (sum(frame_times) / len(frame_times)), 1) if frame_times else 0.0

            with self.lock:
                self.latest_jpeg = jpeg_bytes
                self.latest_frame_time = time.time()
                self.fps = fps
                self.scan_ms = round(scan_elapsed, 1)
                self.staff_present = staff_present
                self.staff_count = on_duty
                self.queue_length = queue_count
                self.avg_wait_seconds = round(avg_dwell, 1)
                self.max_wait_seconds = round(max_dwell, 1)
                self.status = status
                self.current_unattended_seconds = unattend_duration

            # Real-time frame pacing (smooth playback for demo clips)
            if is_file:
                target_frame_time = 1.0 / max(10.0, min(25.0, video_fps))
                elapsed = time.time() - t0
                if elapsed < target_frame_time:
                    time.sleep(target_frame_time - elapsed)

        if cap:
            cap.release()
        if self.grabber:
            self.grabber.stop()
        time.sleep(0.5)

    def _note_customers(self, frame, now):
        """Remember a non-employee face in the shared guest book."""
        book = getattr(self.model_pool, 'customer_book', None)
        if book is None:
            return
        stream = str(self.config.get('stream') or '')
        if not stream.startswith('rtsp://') and not stream.startswith('http'):
            stream = f"{RTSP_BASE}/{stream}"
        camera_id = stream.rstrip('/').split('/')[-1] or self.config.get('id')
        place = self.config.get('name') or camera_id
        candidates = [
            tr for tr in self.tracks
            if tr.misses == 0 and not tr.is_employee and not tr.in_staff_zone and not tr.skip_guest
        ]
        for tr in candidates:
            if tr.customer_id and now - tr.last_touch >= 2:
                book.touch(tr.customer_id, camera_id, place)
                tr.last_touch = now
        pending = [tr for tr in candidates if not tr.customer_id or now - tr.last_guest_check >= 8]
        if not pending:
            return
        pending.sort(key=lambda tr: (tr.bbox[2] - tr.bbox[0]) * (tr.bbox[3] - tr.bbox[1]), reverse=True)
        tr = pending[0]
        if now - tr.last_guest_check < 2:
            return
        tr.last_guest_check = now
        self.model_pool.refresh_staff_gallery()
        emb, photo = self.model_pool.embed_face(frame, tr.bbox, clear_only=True)
        if emb is None:
            return
        score = self.model_pool.staff_score(emb)
        if score >= max(0.55, EMPLOYEE_FACE_SIM):
            tr.skip_guest = True
            return
        if score >= 0.40:
            return
        consider(tr, emb, photo, camera_id, place, book)

    def _render_hud(self, img, staff_poly, queue_poly, tracks, staff_present, staff_count, queue_count, avg_dwell, status, unattend_sec, cap_thresh, serv_mins, in_monitoring=True, is_fallback=False, scale_x=1.0, scale_y=1.0):
        h, w = img.shape[:2]
        overlay = img.copy()
        line_thick = max(3, int(w / 640))
        font_scale = max(0.65, round(w / 2200.0, 2))

        staff_pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in staff_poly], dtype=np.int32)
        cv2.fillPoly(overlay, [staff_pts], (235, 175, 40))
        cv2.polylines(img, [staff_pts], True, (235, 175, 40), line_thick, cv2.LINE_AA)
        for pt in staff_pts:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 8, (235, 175, 40), -1, cv2.LINE_AA)
            cv2.circle(img, (int(pt[0]), int(pt[1])), 8, (255, 255, 255), 2, cv2.LINE_AA)

        queue_pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in queue_poly], dtype=np.int32)
        cv2.fillPoly(overlay, [queue_pts], (40, 210, 245))
        cv2.polylines(img, [queue_pts], True, (40, 210, 245), line_thick, cv2.LINE_AA)
        for pt in queue_pts:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 8, (40, 210, 245), -1, cv2.LINE_AA)
            cv2.circle(img, (int(pt[0]), int(pt[1])), 8, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

        if len(staff_pts) > 0:
            sy = min(h - 15, max(30, staff_pts[0][1] + 28))
            cv2.putText(img, "STAFF ZONE", (staff_pts[0][0] + 8, sy), cv2.FONT_HERSHEY_DUPLEX, font_scale, (235, 175, 40), 1, cv2.LINE_AA)
        if len(queue_pts) > 0:
            qy = min(h - 15, max(30, queue_pts[0][1] + 28))
            cv2.putText(img, "CUSTOMER QUEUE ZONE", (queue_pts[0][0] + 8, qy), cv2.FONT_HERSHEY_DUPLEX, font_scale, (40, 210, 245), 1, cv2.LINE_AA)

        for tr in tracks:
            if tr.misses > 0:
                continue
            x1 = int(tr.bbox[0] * scale_x)
            y1 = int(tr.bbox[1] * scale_y)
            x2 = int(tr.bbox[2] * scale_x)
            y2 = int(tr.bbox[3] * scale_y)
            if tr.role == 'staff':
                color = (255, 190, 40)
                if getattr(tr, 'is_employee', False):
                    who = tr.employee_name or tr.employee_id or f"#{tr.track_id}"
                    label = f"EMPLOYEE {who}"
                else:
                    label = f"STAFF #{tr.track_id}"
                thick = 2
            elif tr.role == 'queue':
                mins = int(tr.dwell_seconds // 60)
                secs = int(tr.dwell_seconds % 60)
                color = (40, 220, 255)
                label = f"QUEUE #{tr.track_id} ({mins}:{secs:02d})"
                thick = 2
            elif tr.role == 'entering_queue':
                color = (180, 220, 240)
                label = f"WAITING... ({tr.dwell_seconds:.1f}s)"
                thick = 1
            else:
                color = (140, 140, 140)
                label = f"Person #{tr.track_id}"
                thick = 1

            cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(img, label, (x1 + 4, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 1, cv2.LINE_AA)

            # Draw Ground-Point (Foot contact dot on floor)
            foot_cx = int((x1 + x2) / 2)
            foot_cy = int(y2 - 2)
            cv2.circle(img, (foot_cx, foot_cy), 5, color, -1, cv2.LINE_AA)
            cv2.circle(img, (foot_cx, foot_cy), 5, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw Mobile Phone Usage Bounding Boxes
        for pb, pc, _ in getattr(self, 'active_phone_detections', []):
            px1, py1, px2, py2 = int(pb[0] * scale_x), int(pb[1] * scale_y), int(pb[2] * scale_x), int(pb[3] * scale_y)
            cv2.rectangle(img, (px1, py1), (px2, py2), COLOR_PHONE, 2)
            phone_lbl = f"USING PHONE {int(pc * 100)}%"
            (tw, th), _ = cv2.getTextSize(phone_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(img, (px1, max(0, py1 - th - 6)), (px1 + tw + 8, py1), COLOR_PHONE, -1)
            cv2.putText(img, phone_lbl, (px1 + 4, max(th + 2, py1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw Customer Agitation / Anger Face Bounding Boxes
        for ab, ac, _, _ in getattr(self, 'active_anger_detections', []):
            ax1, ay1, ax2, ay2 = int(ab[0] * scale_x), int(ab[1] * scale_y), int(ab[2] * scale_x), int(ab[3] * scale_y)
            cv2.rectangle(img, (ax1, ay1), (ax2, ay2), (40, 40, 240), 2)
            anger_lbl = f"AGITATED CUSTOMER {int(ac * 100)}%"
            (tw, th), _ = cv2.getTextSize(anger_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (ax1, max(0, ay1 - th - 6)), (ax1 + tw + 8, ay1), (40, 40, 240), -1)
            cv2.putText(img, anger_lbl, (ax1 + 4, max(th + 2, ay1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        header_h = 40
        cv2.rectangle(img, (0, 0), (w, header_h), COLOR_BG_DARK, -1)
        cv2.putText(img, f"{self.config['name'].upper()}", (14, 27), cv2.FONT_HERSHEY_DUPLEX, 0.60, (240, 240, 240), 1, cv2.LINE_AA)

        if getattr(self, 'phone_usage_active', False):
            cv2.putText(img, "PHONE IN USE", (w - 470, 26), cv2.FONT_HERSHEY_DUPLEX, 0.55, COLOR_PHONE, 1, cv2.LINE_AA)

        if getattr(self, 'anger_active', False):
            cv2.putText(img, "AGITATION ALERT", (w - 660, 26), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 0, 240), 1, cv2.LINE_AA)

        queue_text = f"QUEUE: {queue_count} / {cap_thresh}"
        cv2.putText(img, queue_text, (w // 2 - 90, 26), cv2.FONT_HERSHEY_DUPLEX, 0.55, (40, 220, 255) if queue_count <= cap_thresh else (40, 60, 255), 1, cv2.LINE_AA)

        dot_x = w - 280
        dot_y = 21
        if not in_monitoring or status == 'closed':
            staff_text = f"OFF-SHIFT ({self.monitoring_start}-{self.monitoring_end} IST)"
            staff_col = (148, 163, 184)
        elif staff_present:
            staff_text = f"STAFF: {staff_count} ON DUTY" if staff_count > 0 else "STAFF PRESENT"
            staff_col = COLOR_NORMAL
        elif status == 'unattended':
            mins = unattend_sec // 60
            secs = unattend_sec % 60
            staff_text = f"NO STAFF ({mins}:{secs:02d})"
            staff_col = COLOR_UNATTENDED
        else:
            staff_text = "STAFF AWAY"
            staff_col = COLOR_AWAY

        cv2.circle(img, (dot_x, dot_y), 5, staff_col, -1, cv2.LINE_AA)
        cv2.putText(img, staff_text, (dot_x + 12, 26), cv2.FONT_HERSHEY_DUPLEX, 0.52, staff_col, 1, cv2.LINE_AA)

        if status == 'unattended':
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), COLOR_UNATTENDED, 6)
            banner_h = 44
            cv2.rectangle(img, (0, h - banner_h), (w, h), (20, 20, 180), -1)
            mins = unattend_sec // 60
            secs = unattend_sec % 60
            alert_str = f"ALERT: COUNTER UNATTENDED FOR {mins}m {secs:02d}s - PATIENTS WAITING IN QUEUE"
            (atw, ath), _ = cv2.getTextSize(alert_str, cv2.FONT_HERSHEY_DUPLEX, 0.60, 1)
            cv2.putText(img, alert_str, ((w - atw) // 2, h - 14), cv2.FONT_HERSHEY_DUPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)
        elif is_fallback:
            fb_text = f"STANDBY FEED (Waiting for camera RTSP publisher: {self.config['stream']})"
            cv2.rectangle(img, (0, h - 34), (w, h), (15, 23, 42), -1)
            cv2.putText(img, fb_text, (18, h - 11), cv2.FONT_HERSHEY_DUPLEX, 0.50, (40, 210, 245), 1, cv2.LINE_AA)


# ── Shared Model Pool Singleton ──────────────────────────────────────────────
class ModelPool:
    def __init__(self):
        self.lock = threading.Lock()
        self.face_lock = threading.Lock()
        model_path = MODELS / 'yolo11n.pt'
        if not model_path.exists():
            model_path = ROOT / 'yolo11n.pt'
        if not model_path.exists():
            model_path = MODELS / 'yolo11s.pt'
        if not model_path.exists():
            model_path = pathlib.Path('yolo11n.pt')
        print(f"Loading YOLO person detector from {model_path} on {DEVICE}...")
        self.model = YOLO(str(model_path))
        print("YOLO person detector loaded successfully!")

        # Mobile Phone Detection Model (configured via PHONE_MODEL_FILE)
        configured_phone_model = pathlib.Path(PHONE_MODEL_FILE)
        if configured_phone_model.is_absolute():
            phone_model_path = configured_phone_model
        elif (MODELS / configured_phone_model).exists():
            phone_model_path = MODELS / configured_phone_model
        elif (ROOT / configured_phone_model).exists():
            phone_model_path = ROOT / configured_phone_model
        else:
            phone_model_path = MODELS / configured_phone_model

        self.phone_model_name = phone_model_path.name
        self.phone_using_classes = [0]
        self.phone_not_using_classes = []
        self.phone_mobile_classes = []
        self.phone_query_classes = [0]
        if phone_model_path.exists():
            print(f"Loading Mobile Phone detector from {phone_model_path} on {DEVICE}...")
            self.phone_model = YOLO(str(phone_model_path))
            names = getattr(self.phone_model, 'names', {}) or {}
            using_ids = [int(k) for k, v in names.items() if str(v).strip().lower() == 'using_phone']
            not_using_ids = [int(k) for k, v in names.items() if str(v).strip().lower() == 'not_using_phone']
            mobile_ids = [int(k) for k, v in names.items() if str(v).strip().lower() == 'mobile']
            if using_ids:
                self.phone_using_classes = using_ids
            self.phone_not_using_classes = not_using_ids
            self.phone_mobile_classes = mobile_ids
            self.phone_query_classes = sorted(set(self.phone_using_classes + self.phone_not_using_classes + self.phone_mobile_classes))
            print(
                f"Mobile Phone detector loaded successfully! Model: {self.phone_model_name}, "
                f"Classes: {names}, Query classes: {self.phone_query_classes}"
            )
        else:
            self.phone_model = None
            print(f"Notice: {phone_model_path} not found, mobile phone detection disabled.")

        # YuNet Face Detector & DDAMFN AffectNet-7 Emotion Model (thread-safe via self.face_lock)
        self.anger_detector = None
        if ENABLE_ANGER_DETECTION:
            yunet_path = MODELS / 'face_detection_yunet_2023mar.onnx'
            if not yunet_path.exists():
                yunet_path = ROOT / 'face_detection_yunet_2023mar.onnx'
            if yunet_path.exists():
                try:
                    self.face_detector = cv2.FaceDetectorYN.create(
                        model=str(yunet_path),
                        config="",
                        input_size=(320, 320),
                        score_threshold=0.50,
                        nms_threshold=0.3,
                        top_k=5000,
                        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                        target_id=cv2.dnn.DNN_TARGET_CPU
                    )
                    print(f"YuNet face detector loaded successfully from {yunet_path}!")
                except Exception as e:
                    self.face_detector = None
                    print(f"Notice: Failed to load YuNet face detector: {e}")
            else:
                self.face_detector = None
                print("Notice: YuNet face detector model not found.")

            fer_path = MODELS / 'affecnet7.script'
            if not fer_path.exists():
                fer_path = ROOT / 'affecnet7.script'
            if fer_path.exists():
                try:
                    self.fer_model = torch.jit.load(str(fer_path), map_location="cpu")
                    self.fer_model.eval()
                    print(f"AffecNet-7 expression model loaded successfully from {fer_path}!")
                except Exception as e:
                    self.fer_model = None
                    print(f"Notice: Failed to load AffecNet-7 expression model: {e}")
            else:
                self.fer_model = None
                print("Notice: affecnet7.script expression model not found.")
        else:
            self.face_detector = None
            self.fer_model = None
            print("Notice: Customer anger detection is disabled via configuration.")

        self.employee_detector = None
        self.arcface_sess = None
        self.arcface_input = None
        self.gallery_matrix = None
        self.gallery_people = []
        self.gallery_loaded_at = 0.0
        self._init_employee_matcher()

    def _init_employee_matcher(self):
        det_path = MODELS / 'face_detection_yunet_2023mar.onnx'
        if not det_path.exists():
            det_path = ATTENDANCE_MODELS / 'face_detection_yunet_2023mar.onnx'
        rec_path = ATTENDANCE_MODELS / 'w600k_mbf.onnx'
        if det_path.exists():
            try:
                self.employee_detector = cv2.FaceDetectorYN.create(
                    model=str(det_path),
                    config="",
                    input_size=(320, 320),
                    score_threshold=0.45,
                    nms_threshold=0.3,
                    top_k=50,
                    backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                    target_id=cv2.dnn.DNN_TARGET_CPU
                )
            except Exception as exc:
                self.employee_detector = None
                print(f"Notice: Employee face detector failed: {exc}")
        if rec_path.exists():
            try:
                import onnxruntime as ort
                self.arcface_sess = ort.InferenceSession(str(rec_path), providers=['CPUExecutionProvider'])
                self.arcface_input = self.arcface_sess.get_inputs()[0].name
                print("Employee face match ready (attendance gallery).")
            except Exception as exc:
                self.arcface_sess = None
                print(f"Notice: Employee face model unavailable: {exc}")
        else:
            print(f"Notice: {rec_path} not found, employees in the queue cannot be identified by face.")
        self.refresh_staff_gallery(force=True)

    def refresh_staff_gallery(self, force=False):
        now = time.time()
        if not force and (now - self.gallery_loaded_at) < 45:
            return
        self.gallery_loaded_at = now
        if self.arcface_sess is None or not os.path.exists(ATTENDANCE_DB):
            self.gallery_matrix = None
            self.gallery_people = []
            return
        try:
            conn = sqlite3.connect(ATTENDANCE_DB, timeout=5.0)
            rows = conn.execute(
                'SELECT id, name, embedding_json FROM unique_visitors WHERE embedding_json IS NOT NULL AND embedding_json != ""'
            ).fetchall()
            conn.close()
        except Exception as exc:
            print(f"Staff gallery read failed: {exc}")
            return
        vecs = []
        people = []
        for emp_id, name, raw in rows:
            try:
                arr = np.asarray(json.loads(raw), dtype=np.float32).flatten()
            except Exception:
                continue
            if arr.size != 512:
                continue
            norm = float(np.linalg.norm(arr))
            if norm < 1e-6:
                continue
            label = (name or '').strip() or emp_id
            vecs.append(arr / norm)
            people.append({'id': emp_id, 'name': label})
        with self.face_lock:
            if vecs:
                self.gallery_matrix = np.vstack(vecs).astype(np.float32)
                self.gallery_people = people
            else:
                self.gallery_matrix = None
                self.gallery_people = []

    def embed_face(self, frame, bbox, clear_only=False):
        """Return a normalised face vector and a small portrait, or (None, '')."""
        if self.employee_detector is None or self.arcface_sess is None:
            return None, ''
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h_box = max(1, y2 - y1)
        ox, oy = max(0, x1), max(0, y1)
        crop = frame[oy:min(frame.shape[0], y1 + int(h_box * 0.62)), ox:min(frame.shape[1], x2)]
        if crop.size == 0 or crop.shape[0] < 36 or crop.shape[1] < 36:
            return None, ''
        try:
            with self.face_lock:
                self.employee_detector.setInputSize((crop.shape[1], crop.shape[0]))
                _, faces = self.employee_detector.detect(crop)
                if faces is None or len(faces) == 0:
                    return None, ''
                face = max(faces, key=lambda f: float(f[-1]))
                if float(face[-1]) < 0.45 or len(face) < 14:
                    return None, ''
                if clear_only and not face_is_clear(face):
                    return None, ''
                pts = np.array([
                    [face[4] + ox, face[5] + oy],
                    [face[6] + ox, face[7] + oy],
                    [face[8] + ox, face[9] + oy],
                    [face[10] + ox, face[11] + oy],
                    [face[12] + ox, face[13] + oy],
                ], dtype=np.float32)
                tform, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_DST)
                if tform is None:
                    return None, ''
                warped = cv2.warpAffine(frame, tform, (112, 112), borderValue=0.0)
                blob = np.transpose((warped.astype(np.float32) - 127.5) / 127.5, (2, 0, 1))[np.newaxis, ...]
                emb = self.arcface_sess.run(None, {self.arcface_input: blob})[0][0]
                norm = float(np.linalg.norm(emb))
                if norm < 1e-6:
                    return None, ''
                ok, buf = cv2.imencode('.jpg', warped, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                photo = base64.b64encode(buf).decode('ascii') if ok else ''
                return (emb / norm).astype(np.float32), photo
        except Exception:
            return None, ''

    def staff_score(self, emb):
        if emb is None or self.gallery_matrix is None:
            return 0.0
        sims = self.gallery_matrix @ emb
        return float(sims[int(np.argmax(sims))])

    def match_employee(self, frame, bbox):
        """Return the enrolled employee whose face is on this person, if the match is clear."""
        if self.gallery_matrix is None:
            return None, None, 0.0
        emb, _photo = self.embed_face(frame, bbox)
        if emb is None:
            return None, None, 0.0
        score = self.staff_score(emb)
        if score < EMPLOYEE_FACE_SIM:
            return None, None, score
        sims = self.gallery_matrix @ emb
        person = self.gallery_people[int(np.argmax(sims))]
        return person['id'], person['name'], score


class IdentityWatcher(threading.Thread):
    """Watch an extra cash camera for faces without turning it into a queue counter."""

    def __init__(self, camera, model_pool):
        super().__init__(daemon=True, name=f"Identity-{camera['id']}")
        self.camera = camera
        self.model_pool = model_pool
        self.running = True
        self.grabber = RTSPGrabber(camera['url'])
        self.states = {}

    def run(self):
        self.grabber.start()
        while self.running:
            frame, connected = self.grabber.get_latest_frame()
            book = getattr(self.model_pool, 'customer_book', None)
            if frame is None or book is None or not connected:
                time.sleep(0.6)
                continue
            try:
                with self.model_pool.lock:
                    results = self.model_pool.model.predict(
                        frame, classes=[0], conf=0.35, verbose=False, device=DEVICE, imgsz=640
                    )
                boxes = []
                for result in results:
                    if result.boxes is None or len(result.boxes) == 0:
                        continue
                    boxes.extend(np.nan_to_num(result.boxes.xyxy.cpu().numpy(), nan=0.0).tolist())
                if not boxes:
                    time.sleep(1.2)
                    continue
                boxes.sort(key=lambda item: (item[2] - item[0]) * (item[3] - item[1]), reverse=True)
                self.model_pool.refresh_staff_gallery()
                noted = False
                for box in boxes[:3]:
                    key = int(box[0] // 40)
                    state = self.states.setdefault(key, {})
                    emb, photo = self.model_pool.embed_face(frame, box, clear_only=True)
                    if emb is None:
                        continue
                    score = self.model_pool.staff_score(emb)
                    if score >= 0.50:
                        continue
                    if score < 0.40:
                        consider(state, emb, photo, self.camera['id'], self.camera['name'], book)
                        noted = True
                if not noted:
                    time.sleep(0.4)
            except Exception as exc:
                print(f"Customer camera {self.camera['id']} notice: {exc}", flush=True)
            time.sleep(1.2)
        self.grabber.stop()


# ── Server State & Manager ───────────────────────────────────────────────────
class CounterServer:
    def __init__(self):
        self.store = Store(DB_PATH)
        self.model_pool = ModelPool()
        self.workers = {}
        self.lock = threading.Lock()
        self.running = True

        existing = self.store.get_counters()
        if not existing:
            for c in DEFAULT_INITIAL_COUNTERS:
                self.store.save_counter(c)
            existing = self.store.get_counters()

        for c in existing:
            worker = CounterWorker(c, self.store, self.model_pool)
            self.workers[c['id']] = worker
            worker.start()

        try:
            self.model_pool.customer_book = CustomerBook(str(SEATING_DIR / 'customers.db'))
            print('Customer book shared across the cash and seating cameras.', flush=True)
        except Exception as exc:
            self.model_pool.customer_book = None
            print(f'Notice: customer book unavailable: {exc}', flush=True)

        self.identity_watchers = []
        running_urls = set()
        for c in existing:
            stream = str(c.get('stream') or '')
            if not stream.startswith('rtsp://') and not stream.startswith('http'):
                stream = f"{RTSP_BASE}/{stream}"
            running_urls.add(stream.rstrip('/'))
        for cam in CUSTOMER_CAMERAS:
            if cam['url'].rstrip('/') in running_urls:
                continue
            watcher = IdentityWatcher(cam, self.model_pool)
            self.identity_watchers.append(watcher)
            watcher.start()
            print(f"Watching {cam['name']} for the same guests.", flush=True)

        self.sampler_thread = threading.Thread(target=self._run_trend_sampler, daemon=True, name="TrendSampler")
        self.sampler_thread.start()

    def customer_frame(self, camera_id):
        for watcher in getattr(self, 'identity_watchers', []):
            if watcher.camera.get('id') == camera_id:
                with watcher.grabber.lock:
                    return watcher.grabber.preview_jpeg
        for worker in self.workers.values():
            stream = str(worker.config.get('stream') or '').rstrip('/')
            if not stream.endswith(camera_id):
                continue
            preview = None
            grabber = getattr(worker, 'grabber', None)
            if grabber is not None:
                with grabber.lock:
                    preview = grabber.preview_jpeg
            with worker.lock:
                annotated = worker.latest_jpeg
            return preview or annotated
        return None

    def _run_trend_sampler(self):
        while self.running:
            time.sleep(6.0)
            with self.lock:
                for cid, w in self.workers.items():
                    with w.lock:
                        q_len = w.queue_length
                        avg_wait = w.avg_wait_seconds
                        est_wait_m = round(q_len * w.service_time_mins, 1)
                        staff_p = w.staff_present
                    self.store.record_trend_sample(cid, q_len, avg_wait, est_wait_m, staff_p)

    def get_feed_mode(self):
        global CURRENT_FEED_MODE
        return CURRENT_FEED_MODE

    def set_feed_mode(self, mode=None):
        global CURRENT_FEED_MODE, DB_PATH
        if not mode:
            mode = 'demo' if CURRENT_FEED_MODE == 'live' else 'live'
        mode = 'demo' if str(mode).lower() == 'demo' else 'live'
        
        if mode == CURRENT_FEED_MODE:
            return {'ok': True, 'mode': mode, 'active_db': os.path.basename(str(DB_PATH))}
            
        print(f"[COUNTER TRACKER] Switching feed mode: {CURRENT_FEED_MODE} -> {mode}")
        CURRENT_FEED_MODE = mode
        
        try:
            with open(MODE_STATE_FILE, 'w') as f:
                json.dump({'mode': mode}, f)
        except Exception:
            pass
            
        # Stop existing workers cleanly
        with self.lock:
            old_workers = list(self.workers.values())
            for w in old_workers:
                w.stop()
            self.workers.clear()

        for w in old_workers:
            w.join(timeout=1.5)

        if mode == 'demo':
            DB_PATH = DEMO_DB_PATH
            new_store = Store(DEMO_DB_PATH)
            # Sync user-drawn zones and settings from live store into demo store
            try:
                for lc in self.store.get_counters():
                    cid = lc['id']
                    dc = next((c for c in new_store.get_counters() if c['id'] == cid), None)
                    if dc:
                        dc['staff_zone'] = lc['staff_zone']
                        dc['queue_zone'] = lc['queue_zone']
                        dc['capacity_threshold'] = lc.get('capacity_threshold', 5)
                        dc['service_time_mins'] = lc.get('service_time_mins', 2.5)
                        dc['unattended_seconds'] = lc.get('unattended_seconds', 60)
                        dc['monitoring_start'] = lc.get('monitoring_start', '09:00')
                        dc['monitoring_end'] = lc.get('monitoring_end', '17:00')
                        dc['is_24_7'] = lc.get('is_24_7', False)
                        new_store.save_counter(dc)
                    else:
                        new_store.save_counter(lc)
            except Exception as e:
                print("Counter zone sync note:", e)
            self.store = new_store
        else:
            DB_PATH = LIVE_DB_PATH
            new_store = Store(LIVE_DB_PATH)
            self.store = new_store

        # Start fresh workers
        with self.lock:
            counters = self.store.get_counters()
            for c in counters:
                worker = CounterWorker(c, self.store, self.model_pool)
                self.workers[c['id']] = worker
                worker.start()

        return {'ok': True, 'mode': mode, 'active_db': os.path.basename(str(DB_PATH))}

    def get_state(self, counter_id=None, time_range='today'):
        with self.lock:
            worker_states = {}
            total_queue = 0
            total_wait_sec = 0
            active_counters_count = len(self.workers)
            staffed_counters_count = 0
            unattended_counters_count = 0

            for cid, w in self.workers.items():
                with w.lock:
                    has_jpeg = w.latest_jpeg is not None
                    fps = w.fps
                    scan_ms = w.scan_ms
                    staff_present = w.staff_present
                    staff_count = getattr(w, 'staff_count', 1 if staff_present else 0)
                    q_len = w.queue_length
                    avg_wait = w.avg_wait_seconds
                    status = w.status
                    unattend_sec = w.current_unattended_seconds
                    err = w.error

                if staff_present:
                    staffed_counters_count += 1
                if status == 'unattended':
                    unattended_counters_count += 1

                total_queue += q_len
                total_wait_sec += (q_len * avg_wait)

                in_monitoring, sched_label = w.is_in_monitoring_hours()
                if not in_monitoring:
                    status = 'closed'
                    unattend_sec = 0
                worker_states[cid] = {
                    'fps': fps,
                    'scan_ms': scan_ms,
                    'staff_present': staff_present,
                    'staff_count': staff_count,
                    'queue_length': q_len,
                    'avg_wait_seconds': avg_wait,
                    'est_wait_mins': round((q_len * w.service_time_mins), 1),
                    'status': status,
                    'unattended_seconds': unattend_sec,
                    'error': err,
                    'has_stream': has_jpeg,
                    'is_in_monitoring': in_monitoring,
                    'monitoring_schedule': sched_label,
                    'monitoring_start': getattr(w, 'monitoring_start', '09:00'),
                    'monitoring_end': getattr(w, 'monitoring_end', '17:00'),
                    'is_24_7': getattr(w, 'is_24_7', False),
                    'phone_staff_only': getattr(w, 'phone_staff_only', True),
                    'phone_usage_active': getattr(w, 'phone_usage_active', False),
                    'anger_active': getattr(w, 'anger_active', False),
                    'anger_detected': getattr(w, 'anger_detected_active', getattr(w, 'anger_active', False)),
                    'max_anger_conf': getattr(w, 'max_anger_conf', 0.0),
                }

            # Precompute KPIs per counter
            counter_kpis = {}
            for cid, w_info in worker_states.items():
                c_stats = self.store.get_kpi_stats(counter_id=cid, time_range=time_range)
                w_obj = self.workers.get(cid)
                serv_m = getattr(w_obj, 'service_time_mins', 2.5)
                if time_range == 'today':
                    w_wait_m = round(w_info['avg_wait_seconds'] / 60.0, 1) if w_info['avg_wait_seconds'] >= 10 else round(w_info['queue_length'] * serv_m, 1)
                    counter_kpis[cid] = {
                        'avg_wait_mins': w_wait_m,
                        'current_queue_total': w_info['queue_length'],
                        'max_queue_single': max(c_stats['max_queue'], w_info['queue_length']),
                        'max_queue_time_today': c_stats['max_queue_time'],
                        'staffed_count': 1 if w_info['staff_present'] else 0,
                        'total_staff_active': w_info['staff_count'],
                        'total_counters': 1,
                        'staffed_percentage': 100 if w_info['staff_present'] else 0,
                        'unattended_count': 1 if w_info['status'] == 'unattended' else 0,
                    }
                else:
                    has_data = (c_stats['total_events'] > 0 or c_stats['max_queue'] > 0)
                    counter_kpis[cid] = {
                        'avg_wait_mins': c_stats['hist_avg_wait'],
                        'current_queue_total': int(round(c_stats['hist_avg_queue'])),
                        'max_queue_single': c_stats['max_queue'],
                        'max_queue_time_today': c_stats['max_queue_time'],
                        'staffed_count': 1 if (has_data and w_info['staff_present']) else 0,
                        'total_staff_active': w_info['staff_count'] if has_data else 0,
                        'total_counters': 1,
                        'staffed_percentage': 100 if (has_data and w_info['staff_present']) else 0,
                        'unattended_count': c_stats['unattended_events'],
                    }

            # Combined campus KPIs
            all_stats = self.store.get_kpi_stats(counter_id='all', time_range=time_range)
            current_max = max([w['queue_length'] for w in worker_states.values()]) if worker_states else 0
            total_staff_active = sum(w.get('staff_count', 0) for w in worker_states.values())
            overall_avg_wait_mins = round((total_wait_sec / total_queue / 60.0), 1) if total_queue > 0 else 0.0
            staffed_pct = int(round((staffed_counters_count / active_counters_count * 100))) if active_counters_count > 0 else 0

            if time_range == 'today':
                counter_kpis['all'] = {
                    'avg_wait_mins': overall_avg_wait_mins,
                    'current_queue_total': total_queue,
                    'max_queue_single': max(all_stats['max_queue'], current_max),
                    'max_queue_time_today': all_stats['max_queue_time'],
                    'staffed_count': staffed_counters_count,
                    'total_staff_active': total_staff_active,
                    'total_counters': active_counters_count,
                    'staffed_percentage': staffed_pct,
                    'unattended_count': unattended_counters_count,
                }
            else:
                has_data = (all_stats['total_events'] > 0 or all_stats['max_queue'] > 0)
                counter_kpis['all'] = {
                    'avg_wait_mins': all_stats['hist_avg_wait'],
                    'current_queue_total': int(round(all_stats['hist_avg_queue'])),
                    'max_queue_single': all_stats['max_queue'],
                    'max_queue_time_today': all_stats['max_queue_time'],
                    'staffed_count': staffed_counters_count if has_data else 0,
                    'total_staff_active': total_staff_active if has_data else 0,
                    'total_counters': active_counters_count,
                    'staffed_percentage': staffed_pct if has_data else 0,
                    'unattended_count': all_stats['unattended_events'],
                }

            target_cid = counter_id if (counter_id and counter_id in counter_kpis) else 'all'
            selected_kpis = counter_kpis.get(target_cid, counter_kpis['all'])
            hourly_rush = self.store.get_hourly_rush(counter_id=target_cid, time_range=time_range)

            return {
                'running': True,
                'device': DEVICE,
                'time_range': time_range,
                'counter_id': target_cid,
                'kpis': selected_kpis,
                'counter_kpis': counter_kpis,
                'workers': worker_states,
                'counters': self.store.get_counters(),
                'hourly_rush': hourly_rush,
                'event_counts': self.store.get_event_category_counts(counter_id=target_cid, time_range=time_range),
            }

    def update_counter_zones(self, counter_id, new_zones):
        with self.lock:
            worker = self.workers.get(counter_id)
            if not worker:
                return False, "Counter not found"

            worker.update_zones(new_zones)

            counters = self.store.get_counters()
            target = next((c for c in counters if c['id'] == counter_id), None)
            if target:
                target.update(new_zones)
                self.store.save_counter(target)

            return True, "Zones updated successfully"

    def add_counter(self, config):
        with self.lock:
            cid = config.get('id') or f"counter_{int(time.time())}"
            config['id'] = cid
            if 'staff_zone' not in config:
                config['staff_zone'] = [[0.45, 0.20], [0.85, 0.20], [0.85, 0.70], [0.45, 0.70]]
            if 'queue_zone' not in config:
                config['queue_zone'] = [[0.05, 0.35], [0.44, 0.35], [0.44, 0.95], [0.05, 0.95]]
            if 'monitoring_start' not in config:
                config['monitoring_start'] = '09:00'
            if 'monitoring_end' not in config:
                config['monitoring_end'] = '17:00'
            if 'is_24_7' not in config:
                config['is_24_7'] = False
            if 'phone_staff_only' not in config:
                config['phone_staff_only'] = True

            self.store.save_counter(config)
            worker = CounterWorker(config, self.store, self.model_pool)
            self.workers[cid] = worker
            worker.start()
            return True, config

    def remove_counter(self, counter_id):
        with self.lock:
            worker = self.workers.pop(counter_id, None)
            if worker:
                worker.stop()
            self.store.delete_counter(counter_id)
            return True, "Counter removed"


# ── HTTP Request Handler ─────────────────────────────────────────────────────
_SERVER = None


class Handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')

    def _json(self, code, payload):
        body = json.dumps(payload).encode('utf-8')
        self.send_response(code)
        self._cors()
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path.rstrip('/')

        if path in ('/api/feed-source', '/feed-source'):
            return self._json(200, {
                'mode': _SERVER.get_feed_mode(),
                'active_db': os.path.basename(str(DB_PATH))
            })

        cam_match = re.match(r'^/api/customer-camera/([A-Za-z0-9_]+)\.jpg$', path)
        if cam_match:
            blob = _SERVER.customer_frame(cam_match.group(1))
            if not blob:
                return self._json(404, {'error': 'No frame yet'})
            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(blob)))
            self.end_headers()
            return self.wfile.write(blob)

        if path == '/api/state':
            qs = parse_qs(url.query)
            cid = qs.get('counter_id', [None])[0]
            tr = qs.get('time_range', ['today'])[0]
            return self._json(200, _SERVER.get_state(counter_id=cid, time_range=tr))

        if path == '/api/counters':
            return self._json(200, _SERVER.store.get_counters())

        if path == '/api/trends':
            qs = parse_qs(url.query)
            cid = qs.get('counter_id', [None])[0]
            limit = int(qs.get('limit', [40])[0])
            tr = qs.get('time_range', ['today'])[0]
            trends = _SERVER.store.get_trends(counter_id=cid, limit=limit, time_range=tr)
            return self._json(200, trends)

        if path == '/api/events':
            qs = parse_qs(url.query)
            limit = int(qs.get('limit', [100])[0])
            cid = qs.get('counter_id', [None])[0]
            sev = qs.get('severity', [None])[0]
            cat = qs.get('category', [None])[0]
            tr = qs.get('time_range', ['today'])[0]
            events = _SERVER.store.get_events(limit=limit, counter_id=cid, severity=sev, time_range=tr, category=cat)
            return self._json(200, events)

        if path == '/api/event_counts':
            qs = parse_qs(url.query)
            cid = qs.get('counter_id', [None])[0]
            tr = qs.get('time_range', ['today'])[0]
            counts = _SERVER.store.get_event_category_counts(counter_id=cid, time_range=tr)
            return self._json(200, counts)

        ev_match = re.match(r'^(?:/api)?/events/([a-zA-Z0-9_-]+)/(photo|crop)$', path)
        if ev_match:
            eid, kind = ev_match.group(1), ev_match.group(2)
            blob = _SERVER.store.get_event_photo(eid, kind)
            if not blob:
                return self._json(404, {'error': 'No image found for event'})
            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'private, max-age=3600')
            self.send_header('Content-Length', str(len(blob)))
            self.end_headers()
            return self.wfile.write(blob)

        if path == '/api/hourly_trends':
            qs = parse_qs(url.query)
            cid = qs.get('counter_id', [None])[0]
            tr = qs.get('time_range', ['today'])[0]
            hourly = _SERVER.store.get_hourly_rush(counter_id=cid, time_range=tr)
            return self._json(200, hourly)

        if path.startswith('/devices/') and path.endswith('/snapshot.jpg'):
            cid = path.split('/')[2]
            worker = _SERVER.workers.get(cid)
            if not worker:
                return self._json(404, {'error': 'Counter not found'})
            with worker.lock:
                snap = worker.latest_snapshot
            if not snap:
                test_snap_file = ROOT / f"test_snap_{cid}.jpg"
                if not test_snap_file.exists():
                    test_snap_file = ROOT / "test_snap_recep1.jpg"
                if test_snap_file.exists():
                    snap = test_snap_file.read_bytes()
            if not snap:
                return self._json(503, {'error': 'Snapshot not available yet'})
            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Content-Length', str(len(snap)))
            self.end_headers()
            return self.wfile.write(snap)

        if path.startswith('/devices/') and path.endswith('/stream.mjpg'):
            cid = path.split('/')[2]
            worker = _SERVER.workers.get(cid)
            if not worker:
                return self._json(404, {'error': 'Counter not found'})

            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.end_headers()

            last_sent_time = 0.0
            while worker.running:
                with worker.lock:
                    jpeg = worker.latest_jpeg
                    frame_ts = getattr(worker, 'latest_frame_time', 0.0)

                if jpeg and (frame_ts > last_sent_time or (time.time() - last_sent_time > 1.0)):
                    last_sent_time = frame_ts if frame_ts > 0 else time.time()
                    try:
                        self.wfile.write(b'--frame\r\n')
                        self.wfile.write(b'Content-Type: image/jpeg\r\n')
                        self.wfile.write(f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii'))
                        self.wfile.write(jpeg)
                        self.wfile.write(b'\r\n')
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
                time.sleep(0.02)
            return
        # Static assets
        rel = path.lstrip('/')
        if not rel or rel == '':
            target = DIST_DIR / 'index.html'
        else:
            target = DIST_DIR / rel

        if target.exists() and target.is_file():
            ext = target.suffix.lower()
            mime = MIME_TYPES.get(ext, 'application/octet-stream')
            data = target.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            return self.wfile.write(data)

        index_file = DIST_DIR / 'index.html'
        if index_file.exists():
            data = index_file.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            return self.wfile.write(data)

        return self._json(404, {'error': 'File not found'})

    def do_POST(self):
        url = urlparse(self.path)
        path = url.path.rstrip('/')

        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length) if length > 0 else b'{}'
        try:
            payload = json.loads(body.decode('utf-8'))
        except Exception:
            payload = {}

        if path in ('/api/feed-source', '/feed-source', '/api/feed-source/toggle', '/feed-source/toggle'):
            mode = payload.get('mode')
            res = _SERVER.set_feed_mode(mode)
            return self._json(200, res)

        if path == '/api/counters':
            success, res = _SERVER.add_counter(payload)
            return self._json(201 if success else 400, res)

        if path == '/api/webrtc':
            cid = (payload.get('stream') or payload.get('counter') or '').strip()
            sdp = payload.get('sdp') or ''
            if not cid or not sdp:
                return self._json(400, {'error': 'stream and sdp are required'})

            def get_jpeg(counter_id=cid):
                worker = _SERVER.workers.get(counter_id)
                if not worker:
                    return None
                with worker.lock:
                    annotated = worker.latest_jpeg
                    annotated_at = getattr(worker, 'latest_frame_time', 0) or 0
                grabber = getattr(worker, 'grabber', None)
                preview = None
                preview_at = 0
                if grabber is not None:
                    with grabber.lock:
                        preview = grabber.preview_jpeg
                        preview_at = grabber.preview_time
                if preview and preview_at > annotated_at + 0.4:
                    return preview
                return annotated or preview

            try:
                answer = WEBRTC.offer(sdp, get_jpeg)
            except Exception as exc:
                return self._json(500, {'error': str(exc)[:300]})
            return self._json(200, answer)

        return self._json(404, {'error': 'Endpoint not found'})

    def do_PUT(self):
        url = urlparse(self.path)
        path = url.path.rstrip('/')

        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length) if length > 0 else b'{}'
        try:
            payload = json.loads(body.decode('utf-8'))
        except Exception:
            payload = {}

        if path.startswith('/api/counters/'):
            parts = path.split('/')
            cid = parts[3]
            success, msg = _SERVER.update_counter_zones(cid, payload)
            return self._json(200 if success else 400, {'success': success, 'message': msg})

        return self._json(404, {'error': 'Endpoint not found'})

    def do_DELETE(self):
        url = urlparse(self.path)
        path = url.path.rstrip('/')

        if path == '/api/events':
            qs = parse_qs(url.query)
            cid = qs.get('counter_id', [None])[0]
            _SERVER.store.clear_events(counter_id=cid)
            return self._json(200, {'success': True, 'message': 'Events cleared successfully'})

        if path.startswith('/api/counters/'):
            cid = path.split('/')[3]
            success, msg = _SERVER.remove_counter(cid)
            return self._json(200 if success else 400, {'success': success, 'message': msg})

        return self._json(404, {'error': 'Endpoint not found'})


WEBRTC = WebRTCHub()


def run(host='0.0.0.0', port=8195):
    global _SERVER
    _SERVER = CounterServer()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"\n=======================================================")
    print(f" Harley's — Counter & Queue Monitoring System")
    print(f" Running on http://{host}:{port}")
    print(f" Inference Device: {DEVICE}")
    print(f"=======================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _SERVER.running = False
        for w in _SERVER.workers.values():
            w.stop()
        server.server_close()


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8195))
    run(port=port)
