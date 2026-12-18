import urllib.request
import urllib.error
import os

boundary = '----Boundary123'
fbytes = open('wild_samples/wild_05_phone_selfie_cataract.png', 'rb').read()
body = b'--' + boundary.encode() + b'\r\nContent-Disposition: form-data; name="file"; filename="wild_05.png"\r\nContent-Type: image/png\r\n\r\n' + fbytes + b'\r\n--' + boundary.encode() + b'--\r\n'
req = urllib.request.Request('http://127.0.0.1:5000/predict?gradcam=0', data=body, headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})

try:
    with urllib.request.urlopen(req) as res:
        print('SUCCESS:', res.read().decode())
except urllib.error.HTTPError as e:
    print('HTTP ERROR:', e.code, e.read().decode())
