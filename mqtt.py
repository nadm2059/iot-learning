"""Virtual hardware nodes publish readings; a collector gathers them over MQTT."""
import json
import threading

import paho.mqtt.client as mqtt
import pandas as pd

TOPIC = "homes/{household}/{device}"


def new_client():
    return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)


def collect(readings, host="localhost", port=1883, timeout=60):
    """Publish every reading from one node per household and return what arrives."""
    received, expected = [], len(readings)
    subscribed, done = threading.Event(), threading.Event()

    def on_message(client, userdata, msg):
        try:
            data = json.loads(msg.payload)
            received.append({k: data[k] for k in readings.columns})
        except (ValueError, KeyError, TypeError):
            return  # ignore malformed messages
        if len(received) >= expected:
            done.set()

    collector = new_client()
    collector.on_connect = lambda c, *a: c.subscribe("homes/+/+", qos=1)
    collector.on_subscribe = lambda *a: subscribed.set()
    collector.on_message = on_message
    collector.connect(host, port)
    collector.loop_start()
    nodes = []
    try:
        if not subscribed.wait(10):
            raise TimeoutError("collector could not subscribe")
        for household, rows in readings.groupby("household"):
            node = new_client()
            node.max_queued_messages_set(0)
            node.connect(host, port)
            node.loop_start()
            nodes.append(node)
            for r in rows.to_dict("records"):
                r["timestamp"] = r["timestamp"].isoformat()
                node.publish(TOPIC.format(**r), json.dumps(r), qos=1)
        if not done.wait(timeout):
            print(f"warning: received {len(received)} of {expected} messages")
    finally:
        for client in nodes + [collector]:
            client.disconnect()
            client.loop_stop()
    return pd.DataFrame(received, columns=readings.columns)
