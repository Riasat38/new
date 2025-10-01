import subprocess
import time
import sys

def run_command(title, command):
    """Run command in new terminal window"""
    try:
        if sys.platform == "win32":
            subprocess.Popen(
                f'cmd /c start cmd /k "title {title} && {command}"',
                shell=True
            )
        return True
    except Exception as e:
        print(f"❌ Failed to start {title}: {e}")
        return False

def main():
    print("🧪 TESTING: Minimal Federated Learning System")
    print("=" * 50)
    
    print("📡 Starting Server...")
    if run_command("MINIMAL SERVER", "python ms.py"):
        print("✅ Server started")
        time.sleep(8)  # Wait for server to initialize
    
    print("\n🎯 Starting Clients...")
    for i in range(2):
        if run_command(f"MINIMAL CLIENT {i}", f"python mc.py --client-id {i}"):
            print(f"✅ Client {i} started")
            time.sleep(3)
    
    print("\n" + "=" * 50)
    print("✅ Test system launched!")
    print("💡 This minimal version should work without TensorFlow issues")
    print("📊 Check the windows for training progress (5 rounds)")
    print("=" * 50)

if __name__ == "__main__":
    main()