from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import requests
import base64
import os
import re
import json

app = Flask(__name__, static_folder='.')
CORS(app)

# ── Put your NVIDIA NIM API key here ─────────────────────────────────────────
NVIDIA_API_KEY = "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"
# Get free key from: https://build.nvidia.com
# OR set as env variable: export NVIDIA_API_KEY=nvapi-...
# ─────────────────────────────────────────────────────────────────────────────

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "meta/llama-4-maverick-17b-128e-instruct"


@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/scan', methods=['POST'])
def scan():
    try:
        data      = request.json
        image_b64 = data.get('image')
        mime_type = data.get('mime_type', 'image/png')

        key = NVIDIA_API_KEY if NVIDIA_API_KEY.startswith('nvapi-') \
              else os.environ.get('NVIDIA_API_KEY', '')
        if not key:
            return jsonify({'error': 'NVIDIA API key not set. Edit app.py line 13.'}), 400

        PROMPT = """You are analyzing a SignIQ Remote Monitoring dashboard screenshot.

YOUR TASK: Count online and offline screens, and list every screen with its name.

STEP 1 - READ THE HEADER
Look near the top for text like "Total: 40   Successfully: 28"
- "Total" number = total screens
- "Successfully" number = online/playing screens

STEP 2 - IDENTIFY EACH THUMBNAIL STATUS
Look at each thumbnail box carefully:
- ONLINE (online: true) = thumbnail shows REAL CONTENT: actual photo, video frame, colorful advertisement, banner, weather widget with orange/colorful background, any real visual media
- OFFLINE (online: false) = thumbnail is GREY/LIGHT GREY with a small placeholder icon (4 squares or broken image icon) in the center — NO real content visible, just a grey empty box

STEP 3 - READ EACH SCREEN NAME
Read the label text EXACTLY as shown below each thumbnail. Include numbers like -2046, -8954, -3147.

STEP 4 - OUTPUT ONLY JSON
Return ONLY valid JSON. No markdown. No explanation. No code fences.

{
  "total": <number from Total field in header>,
  "online_count": <number from Successfully field in header>,
  "screens": [
    {"name": "EXACT SCREEN NAME", "online": true, "group": "Default Group"},
    {"name": "EXACT SCREEN NAME", "online": false, "group": "Default Group"}
  ]
}

IMPORTANT RULES:
1. Use the "Successfully" header number as online_count — do NOT recount from thumbnails
2. Grey box with placeholder icon = offline (online: false)
3. Any real image/video/colorful content = online (online: true)
4. List ALL screens — screens array length must equal the Total number
5. Copy screen names EXACTLY as shown, preserving numbers and special characters"""

        image_url = f"data:{mime_type};base64,{image_b64}"

        payload = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url}
                        },
                        {
                            "type": "text",
                            "text": PROMPT
                        }
                    ]
                }
            ],
            "max_tokens": 4096,
            "temperature": 0.05   # Lower = more consistent, less creative
        }

        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            f"{NVIDIA_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=90
        )

        if response.status_code != 200:
            err = response.json()
            msg = err.get('message') or err.get('error', {}).get('message') or response.text[:300]
            return jsonify({'error': f"Nvidia API error: {msg}"}), 400

        resp_json = response.json()
        raw = resp_json['choices'][0]['message']['content'].strip()

        # Strip markdown fences if model added them
        fence = re.search(r'```(?:json)?\s*([\s\S]*?)```', raw)
        if fence:
            raw = fence.group(1).strip()

        # Extract JSON object (find outermost { })
        fb, lb = raw.find('{'), raw.rfind('}')
        if fb > -1 and lb > fb:
            raw = raw[fb:lb+1]

        parsed = json.loads(raw)

        if 'screens' not in parsed or not isinstance(parsed['screens'], list):
            return jsonify({'error': 'Unexpected response format from AI'}), 500

        # --- FIX: Force online count to match header "Successfully" number ---
        # If AI says online_count from header, trust that over individual flags
        header_online = parsed.get('online_count', None)
        header_total  = parsed.get('total', len(parsed['screens']))

        screens = parsed['screens']

        # Count how many AI marked online
        ai_online_count = sum(1 for s in screens if s.get('online', False))

        # If AI's per-screen count doesn't match header, adjust
        # Strategy: trust online:true/false flags but report the header number for stats
        correction_note = None
        if header_online is not None and ai_online_count != header_online:
            correction_note = (
                f"Header says {header_online} online but AI flagged {ai_online_count} — "
                f"showing header count in stats, individual flags may differ slightly"
            )

        return jsonify({
            'success': True,
            'data': {
                'total': header_total,
                'online_count': header_online if header_online is not None else ai_online_count,
                'screens': screens,
            },
            'model': MODEL,
            'correction_note': correction_note,
            'raw_ai_online_count': ai_online_count
        })

    except json.JSONDecodeError as e:
        return jsonify({'error': f'JSON parse error: {str(e)} | Raw: {raw[:300]}'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/models', methods=['GET'])
def list_models():
    key = NVIDIA_API_KEY if NVIDIA_API_KEY.startswith('nvapi-') \
          else os.environ.get('NVIDIA_API_KEY', '')
    try:
        r = requests.get(
            f"{NVIDIA_BASE_URL}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=10
        )
        return jsonify(r.json())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("  SignIQ Monitor — Nvidia NIM Edition")
    print(f"  Model: {MODEL}")
    print("  Open browser → http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))