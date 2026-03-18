import requests
import os
from flask import Flask, send_file
import threading

# ---------------- CONFIGURATION ---------------- #
# Server endpoint to upload the files
UPLOAD_URL = "https://chatbot2-ktaa.onrender.com/upload"

# Client info
CLIENT_ID = "client1"
WEIGHTS_FILE = "client_1_weights.h5"
TOKENIZER_FILE = "tokenizer.pkl"

# Flask app to expose download route
app = Flask(__name__)

# ---------------- UPLOAD FUNCTION ---------------- #
def upload_files():
    # Check if files exist
    if not os.path.exists(WEIGHTS_FILE):
        print(f"❌ File '{WEIGHTS_FILE}' not found!")
        return
    if not os.path.exists(TOKENIZER_FILE):
        print(f"❌ File '{TOKENIZER_FILE}' not found!")
        return

    try:
        # Upload both files
        with open(WEIGHTS_FILE, 'rb') as w_file, open(TOKENIZER_FILE, 'rb') as t_file:
            files = {
                'weights': w_file,
                'tokenizer': t_file
            }
            data = {'client_id': CLIENT_ID}
            print(f"⏳ Uploading {WEIGHTS_FILE} and {TOKENIZER_FILE} to server...")

            response = requests.post(UPLOAD_URL, files=files, data=data)

        if response.status_code == 200:
            print("✅ Upload successful!")
            print("Server Response:", response.json())
        else:
            print(f"❌ Upload failed with status code: {response.status_code}")
            print(response.text)

    except Exception as e:
        print("❌ Error during upload:", str(e))

# ---------------- DOWNLOAD ROUTE ---------------- #
@app.route('/download/<filename>', methods=['GET'])
def download_file(filename):
    if os.path.exists(filename):
        return send_file(filename, as_attachment=True)
    else:
        return {"status": "error", "message": "File not found"}, 404

# ---------------- RUN FLASK IN THREAD ---------------- #
def start_flask():
    app.run(host='0.0.0.0', port=5001)  # Port can be changed if needed

# ---------------- MAIN ---------------- #
if __name__ == "_main_":
    # Start Flask server in a separate thread
    flask_thread = threading.Thread(target=start_flask)
    flask_thread.daemon = True
    flask_thread.start()

    # Upload the files to central server
    upload_files()

    print(f"📡 Client download route is running at: http://<CLIENT_IP>:6000/download/<filename>")
    print("🛑 Keep this script running so the server can download the files when needed.")

    # Keep the main thread alive
    flask_thread.join()