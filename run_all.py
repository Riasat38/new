import subprocess
import time
import sys
import os

"""
    first stem create the virtual environment
    python venv .venv
    then activate it
    .venv\Scripts\activate
    then install the required packages
    pip install -r requirements.txt 
    
    ***** NOTE: to run the specific version of torch configure the requirements.txt file it is given there reasearch and edit.

    then run the run_all.py

    test folders are initial tests I ran on flower

    sybil_client and sybil_server.py is codes from ai with cmplete implementation and the script to run that is run.py

    rest of the files are our concern. I'll add the system specification 

    the attck application codes and evaluation are given there. apply it. I am trying to implement the digital twin . so far no luck time : 2:14 am 2nd October,2025

    time : 2:32 am 2nd October,2025 and digital twin was created after trying for 2 days. but graph build kora lagbe
"""



def run_windows_command(command, title):
    """Run command in new Windows terminal"""
    try:
        subprocess.Popen(
            f'cmd /c start cmd /k "title {title} && {command}"', 
            shell=True
        )
        return True
    except Exception as e:
        print(f"Failed to start {title}: {e}")
        return False

def main():
    print("🚀 Starting Federated Learning System")
    print("=" * 50)
    
    # Clean up any existing TensorFlow dependencies
    print("🛠️  Setting up environment...")
    
    # Start server
    print("📡 STEP 1: Starting FL Server...")
    if run_windows_command("python server.py", "FL Server"):
        print("✅ Server started")
        print("⏳ Waiting 8 seconds for server initialization...")
        time.sleep(8)
    else:
        print("❌ Failed to start server")
        return
    
    # Start clients
    print("\n🎯 STEP 2: Starting FL Clients...")
    clients_started = 0
    for i in range(5):
        if run_windows_command(f"python client.py --client-id {i+1}", f"FL Client {i+1}"):
            print(f"✅ Client {i+1} started")
            clients_started += 1
            time.sleep(3)
        else:
            print(f"❌ Failed to start Client {i+1}")
    
    print("\n" + "=" * 50)
    print(f"🎉 SYSTEM STARTED: {clients_started} clients connected")
    print("💡 Training will run for 5 rounds automatically")
    print("🛑 Close windows manually when done")
    print("=" * 50)

if __name__ == "__main__":
    main()