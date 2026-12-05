"""Measure a localhost TCP cascade using a separate cloud process and precomputed flow inputs."""

import json
import multiprocessing as mp
from pathlib import Path
import platform
import socket
import struct
import sys
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from review_fit import cohort, encode


def receive(sock, size):
    buf = bytearray()
    while len(buf) < size:
        packet = sock.recv(size - len(buf))
        if not packet:
            raise ConnectionError("Incomplete frame")
        buf.extend(packet)
    return buf


def server(out, pipe):
    torch.set_num_threads(1)
    scaler, encoder, _, _ = joblib.load(out / "edge.joblib")
    cloud = joblib.load(out / "cloud.joblib")
    with threadpool_limits(1), socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        pipe.send(listener.getsockname())
        conn, _ = listener.accept()
        with conn:
            while True:
                count, width = struct.unpack("!II", receive(conn, 8))
                if count == 0:
                    break
                x = np.frombuffer(receive(conn, count * width * 4), dtype="<f4").reshape(
                    count, width
                )
                z = encode("ae", encoder, scaler.transform(x)) if width == 77 else x
                conn.sendall(cloud.predict(z).astype("uint8").tobytes())


def request(sock, x):
    nx, width = x.shape
    packet = struct.pack("!II", nx, width) + x.astype("<f4", copy=False).tobytes()
    sock.sendall(packet)
    reply = receive(sock, nx)
    return np.frombuffer(reply, dtype="uint8"), len(packet) + len(reply)


def measure(out):
    torch.set_num_threads(1)
    scaler, encoder, gate, threshold = joblib.load(out / "edge.joblib")
    raw_gate, raw_threshold = joblib.load(out / "raw_gate.joblib")
    joblib.dump((scaler, encoder, raw_gate, raw_threshold), out / "hybrid_edge.joblib")
    x = np.load(out / "features.npy", mmap_mode="r")[np.load(out / "bench_rows.npy")]
    meta = pd.read_parquet(out / "manifest.parquet")
    meta["domain"] = np.where(meta.file == 0, "2017", "2018")
    train = np.concatenate([cohort(meta, d, 0, 500, 11) for d in ("2017", "2018")])
    tree = DecisionTreeClassifier(max_depth=8, random_state=11).fit(
        scaler.transform(np.load(out / "features.npy", mmap_mode="r")[train]), meta.y.iloc[train]
    )
    joblib.dump(tree, out / "local_tree.joblib")
    info = json.loads((out / "data.json").read_text())
    (out / "schema.json").write_text(json.dumps({k: info[k] for k in ("features", "labels")}))
    pipe, child = mp.Pipe()
    process = mp.Process(target=server, args=(out, child))
    process.start()
    results = []
    try:
        if not pipe.poll(90):
            raise TimeoutError("Cloud startup timeout")
        with socket.create_connection(pipe.recv(), timeout=30) as sock:
            for batch, n in [(1, 400), (128, 100)]:
                for mode in ["always_cloud", "cascade", "gate_before_encoder", "local_tree"]:
                    durations, byte_counts, escalations, predictions = [], [], [], []
                    for i in range(n + 8):
                        block = x[i * batch : (i + 1) * batch]
                        start = perf_counter_ns()
                        if mode == "cascade":
                            z = encode("ae", encoder, scaler.transform(block))
                            flag = gate.predict_proba(z)[:, 1] >= threshold
                            sent = int(flag.sum())
                            size = 0
                            pred = np.zeros(len(block), dtype="uint8")
                            if sent:
                                pred[flag], size = request(sock, z[flag])
                        elif mode == "gate_before_encoder":
                            scaled = scaler.transform(block)
                            flag = raw_gate.predict_proba(scaled)[:, 1] >= raw_threshold
                            sent = int(flag.sum())
                            size = 0
                            pred = np.zeros(len(block), dtype="uint8")
                            if sent:
                                pred[flag], size = request(
                                    sock, encode("ae", encoder, scaled[flag])
                                )
                        elif mode == "always_cloud":
                            sent = len(block)
                            pred, size = request(sock, block)
                        else:
                            pred = tree.predict(scaler.transform(block))
                            sent = size = 0
                        elapsed = (perf_counter_ns() - start) / 1e6
                        if i >= 8:
                            durations.append(elapsed)
                            byte_counts.append(size)
                            escalations.append(sent)
                            predictions.extend(pred)
                    # Verify live path against frozen offline decisions, outside timing.
                    original = x[8 * batch : (n + 8) * batch]
                    expected_z = encode("ae", encoder, scaler.transform(original))
                    cloud = joblib.load(out / "cloud.joblib")
                    expected = cloud.predict(expected_z)
                    if mode == "cascade":
                        expected[gate.predict_proba(expected_z)[:, 1] < threshold] = 0
                    if mode == "local_tree":
                        expected = tree.predict(scaler.transform(original))
                    if mode == "gate_before_encoder":
                        expected[
                            raw_gate.predict_proba(scaler.transform(original))[:, 1] < raw_threshold
                        ] = 0
                    assert np.array_equal(predictions, expected)
                    results.append(
                        dict(
                            batch=batch,
                            mode=mode,
                            requests_including_local=n,
                            median_batch_ms=float(np.median(durations)),
                            p95_batch_ms=float(np.percentile(durations, 95)),
                            p99_batch_ms=float(np.percentile(durations, 99)),
                            flows_per_second=n * batch * 1000 / sum(durations),
                            application_bytes_per_flow=sum(byte_counts) / (n * batch),
                            escalation=sum(escalations) / (n * batch),
                        )
                    )
            sock.sendall(struct.pack("!II", 0, 0))
    finally:
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join()
    if process.exitcode:
        raise RuntimeError(f"Cloud exited with {process.exitcode}")
    (out / "benchmark.json").write_text(
        json.dumps(
            dict(
                platform=platform.platform(),
                processor=platform.processor(),
                logical_processors=psutil.cpu_count(),
                schema_bytes=(out / "schema.json").stat().st_size,
                edge_bundle_bytes=(out / "edge.joblib").stat().st_size
                + (out / "schema.json").stat().st_size,
                cloud_classifier_bytes=(out / "cloud.joblib").stat().st_size,
                hybrid_bundle_bytes=(out / "hybrid_edge.joblib").stat().st_size
                + (out / "schema.json").stat().st_size,
                rows=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        measure(Path(sys.argv[1]))
