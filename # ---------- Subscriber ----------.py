# ---------- Subscriber ----------
# Connect to HiveMQ Cloud and subscribe to your topic

import paho.mqtt.client as mqtt
import json
import csv
import os

# MQTT Broker
broker = "fd3b0c3308df4ffabd0bed44e849c88f.s1.eu.hivemq.cloud"
port = 8883
username = "sensoriot"
password = "Lkp676.eW"
topic = "room1/environment"

# CSV-file
filename = "iot_data.csv"

if not os.path.exists(filename):
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp", "device_id", "temperature", "humidity", "alert"])

# Write to CSV on message
def on_message(client, userdata, msg):
    data = json.loads(msg.payload.decode())

    print("Received:", data)

    with open(filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            data["timestamp"],
            data["device_id"],
            data["temperature"],
            data["humidity"],
            data["alert"]
        ])

# MQTT callback
def on_connect(client, userdata, flags, rc):
    print("Connected with result code", rc)
    client.subscribe(topic)

# MQTT client
client = mqtt.Client()
client.username_pw_set(username, password)
client.tls_set()

client.on_connect = on_connect
client.on_message = on_message

client.connect(broker, port)

print("Listening for data...")

client.loop_forever()