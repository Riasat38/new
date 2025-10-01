import subprocess
import time

NUM_CLIENTS = 20
ATTACKER_IDS = [17, 18, 19]  # Example: last 3 clients are Sybil attackers

# Start server
server_proc = subprocess.Popen(["python", "sybil_server.py"])
time.sleep(5)  # Wait for server to start

# Start clients
client_procs = []
for i in range(NUM_CLIENTS):
    attack_level = 0
    if i in ATTACKER_IDS:
        attack_level = 3  # Level-3 Sybil attack
    client_procs.append(subprocess.Popen([
        "python", "sybil_client.py", "--client-id", str(i), "--attack-level", str(attack_level)
    ]))

# Wait for all clients to finish
for proc in client_procs:
    proc.wait()

# Stop server
server_proc.terminate()
