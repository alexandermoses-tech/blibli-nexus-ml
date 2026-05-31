import ray
from ray import serve
from serve import M1DelayPredictor
import time

ray.init()
serve.start(http_options={"port": 8001})
serve.run(M1DelayPredictor.bind())

print("M1 Ray Serve running at http://localhost:8001/ml/m1/predict")
time.sleep(9999)