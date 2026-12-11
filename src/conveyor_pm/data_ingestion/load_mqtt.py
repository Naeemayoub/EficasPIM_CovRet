import json

from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt


class MQTTLoader:

    def __init__(
        self,
        broker,
        topic,
        output_path,
        port=1883
    ):

        self.broker = broker
        self.topic = topic
        self.port = port

        self.output_path = Path(output_path)

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2
        )

        self.client.on_connect = self.on_connect

        self.client.on_message = self.on_message

    def on_connect(
        self,
        client,
        userdata,
        flags,
        reason_code,
        properties
    ):

        if reason_code == 0:

            client.subscribe(
                self.topic,
                qos=1
            )

            print("MQTT connected")

        else:

            print(
                f"MQTT connection failed: {reason_code}"
            )

    def on_message(
        self,
        client,
        userdata,
        message
    ):

        raw_payload = message.payload.decode(
            "utf-8",
            errors="replace"
        )

        record = {

            "received_timestamp": (
                datetime.now(timezone.utc).isoformat()
            ),

            "topic": message.topic,

            "raw_payload": raw_payload
        }

        try:

            record["payload"] = json.loads(raw_payload)

        except json.JSONDecodeError:

            record["parse_error"] = True

        with self.output_path.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(record) + "\n"
            )

    def start(self):

        self.client.connect(
            self.broker,
            self.port,
            keepalive=60
        )

        self.client.loop_forever()