"""Exercise retries/resume against a local HTTP server, including truncated bodies."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
import socket
import threading
import pytest

spec = importlib.util.spec_from_file_location('download_bridge',Path(__file__).resolve().parents[1]/'scripts/download_bridge.py')
download = importlib.util.module_from_spec(spec); spec.loader.exec_module(download)
DATA = b'bridge-action-data\n'*10000


@contextmanager
def server(ignore_range=False, truncate_once=False, fail=False):
    class Handler(BaseHTTPRequestHandler):
        gets = []
        truncated = False
        def log_message(self,*args): pass
        def do_HEAD(self):
            self.send_response(200); self.send_header('Content-Length',str(len(DATA))); self.end_headers()
        def do_GET(self):
            self.__class__.gets.append(self.headers.get('Range'))
            if fail:
                self.send_error(503); return
            offset = int(self.headers['Range'].split('=')[1].split('-')[0]) if self.headers.get('Range') and not ignore_range else 0
            payload = DATA[offset:]
            self.send_response(206 if offset else 200)
            if offset: self.send_header('Content-Range',f'bytes {offset}-{len(DATA)-1}/{len(DATA)}')
            self.send_header('Content-Length',str(len(payload))); self.end_headers()
            if truncate_once and not self.__class__.truncated:
                self.__class__.truncated = True
                self.wfile.write(payload[:len(payload)//2]); self.wfile.flush()
                self.connection.shutdown(socket.SHUT_RDWR); self.connection.close()
            else:
                self.wfile.write(payload)
    http = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread = threading.Thread(target=http.serve_forever,daemon=True); thread.start()
    try: yield f'http://127.0.0.1:{http.server_port}/',Handler
    finally: http.shutdown(); http.server_close(); thread.join()


def test_resume_partial_with_range(tmp_path):
    (tmp_path/'shard.partial').write_bytes(DATA[:2345])
    with server() as (base,handler):
        result = download.download_file(base,tmp_path,'shard',timeout=2,backoff=0)
        assert handler.gets == ['bytes=2345-']
    assert result['resumed_from']==2345
    assert (tmp_path/'shard').read_bytes()==DATA
    assert not (tmp_path/'shard.partial').exists()


def test_truncated_response_retries_from_saved_offset(tmp_path):
    with server(truncate_once=True) as (base,handler):
        download.download_file(base,tmp_path,'shard',timeout=2,backoff=0)
        assert handler.gets == [None,f'bytes={len(DATA)//2}-']
    assert (tmp_path/'shard').read_bytes()==DATA


def test_server_ignoring_range_replaces_instead_of_appends(tmp_path):
    (tmp_path/'shard.partial').write_bytes(DATA[:555])
    with server(ignore_range=True) as (base,_):
        download.download_file(base,tmp_path,'shard',timeout=2,backoff=0)
    assert (tmp_path/'shard').read_bytes()==DATA


def test_existing_complete_file_is_size_checked_and_skipped(tmp_path):
    (tmp_path/'shard').write_bytes(DATA)
    with server() as (base,handler):
        result = download.download_file(base,tmp_path,'shard',timeout=2,backoff=0)
        assert result['skipped'] and not handler.gets


def test_failure_never_publishes_partial_as_complete(tmp_path):
    (tmp_path/'shard.partial').write_bytes(DATA[:100])
    with server(fail=True) as (base,handler):
        with pytest.raises(RuntimeError,match='after 2 attempts'):
            download.download_file(base,tmp_path,'shard',retries=2,timeout=2,backoff=0)
        assert len(handler.gets)==2
    assert not (tmp_path/'shard').exists()
    assert (tmp_path/'shard.partial').read_bytes()==DATA[:100]
