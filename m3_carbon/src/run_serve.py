import ray
from ray import serve
from serve import M3CarbonCalculator
import time

ray.init()
serve.start(http_options={"port": 8003})
serve.run(M3CarbonCalculator.bind(), route_prefix="/")

print("M3 Ray Serve running at http://localhost:8003/ml/m3/carbon")
time.sleep(9999)