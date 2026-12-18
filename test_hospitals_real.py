import time
import json
import backend.app as app

app.HOSPITALS_CACHE.clear()
app.GEOCODE_CACHE.clear()
client = app.app.test_client()

# 1. Geocode Madurai
t0 = time.perf_counter()
res_geo = client.get('/api/geocode?q=Madurai')
t_geo = (time.perf_counter() - t0) * 1000
data_geo = res_geo.get_json()
print("=== GEOCODE RESULT: /api/geocode?q=Madurai ===")
print(f"Status Code: {res_geo.status_code}")
print(f"Latency: {t_geo:.1f} ms")
print(f"Response: {json.dumps(data_geo, indent=2)}")

# 2. Hospitals for Madurai GPS (lat=9.9252, lng=78.1198)
t0 = time.perf_counter()
res_hosp = client.get('/api/hospitals?lat=9.9252&lng=78.1198')
t_hosp = (time.perf_counter() - t0) * 1000
data_hosp = res_hosp.get_json()
print("\n=== HOSPITALS RESULT: /api/hospitals?lat=9.9252&lng=78.1198 ===")
print(f"Status Code: {res_hosp.status_code}")
print(f"Latency: {t_hosp:.1f} ms")
print(f"Count: {data_hosp.get('count', 0)}")
print(f"Answering Mirror: {data_hosp.get('mirror', 'Direct / Fallback')}")
hospitals = data_hosp.get('hospitals', [])
print(f"Top 3 Hospital Names:")
for i, h in enumerate(hospitals[:3]):
    print(f"  {i+1}. {h['name']} ({h.get('distance_km')} km away, Eye Specialist: {h.get('is_eye')})")
